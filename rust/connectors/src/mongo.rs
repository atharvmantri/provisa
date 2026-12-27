// REQ-2489: a MongoDB source, read live on an engine with no native in-place connector for it.
// Provisa's query compiler writes each read's find (provisa/mongodb/code_source.py) and gives it in
// the read's context as MongoDB's Extended JSON: its filter, projection, and sort and limit where
// they are exact. This runs it with MongoDB's own driver and sends each batch of documents as the
// cursor answers it, each column the value at its document path, typed as the call's schema types
// it. A call cancelled before its last batch drops the cursor, which the driver kills on the
// server. One client serves every call, made again when a secret it was made with is rotated.

use std::sync::Arc;
use std::time::Duration;

use arrow::array::{
    ArrayRef, BooleanBuilder, Date32Builder, Float64Builder, Int64Builder, RecordBatch,
    RecordBatchOptions, StringBuilder, TimestampMicrosecondBuilder,
};
use arrow::datatypes::{DataType, Schema, TimeUnit};
use mongodb::bson::{Bson, Document};
use mongodb::options::{ClientOptions, Credential, ServerAddress};
use mongodb::Client;
use tokio::sync::{mpsc, Mutex};

use crate::python::{self, Raised};
use crate::rows::BATCH;
use crate::secret::{self, Asked};
use crate::value::Value;

/// How long the driver looks for a server to read from before the read fails, as the native
/// reader's client waits (provisa/mongodb/fetch.py).
const SELECTION: Duration = Duration::from_secs(30);
/// How many batches wait to be sent before the cursor is asked for the next.
const WAITING: usize = 1;
const SCHEMES: [&str; 2] = ["mongodb://", "mongodb+srv://"];

/// How a column's values are read from a document (code_source.decoding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Decoding {
    Text,
    Integer,
    Double,
    Decimal,
    Boolean,
    Date,
    Timestamp,
    Json,
}

impl Decoding {
    fn named(name: &str) -> Result<Self, String> {
        Ok(match name {
            "text" => Self::Text,
            "integer" => Self::Integer,
            "double" => Self::Double,
            "decimal" => Self::Decimal,
            "boolean" => Self::Boolean,
            "date" => Self::Date,
            "timestamp" => Self::Timestamp,
            "json" => Self::Json,
            other => return Err(format!("a MongoDB column is not read as {other:?}")),
        })
    }
}

struct Column {
    name: String,
    path: Vec<String>,
    decoding: Decoding,
}

struct Table {
    name: String,
    columns: Vec<Column>,
}

/// A value the operations give as written, or as the declared secret it is read from.
#[derive(Clone)]
enum Given {
    Written(String),
    Secret(String),
}

impl Given {
    fn read(value: &Value<'static>, name: &str) -> Result<Self, String> {
        match value {
            Value::Str(_) => Ok(Self::Written(
                value
                    .as_str()
                    .ok_or("a MongoDB source's value is text")?
                    .to_owned(),
            )),
            Value::Map(_) => value
                .get("$secret")
                .and_then(Value::as_str)
                .map(|secret| Self::Secret(secret.to_owned()))
                .ok_or_else(|| format!("a MongoDB source's {name} names its declared secret")),
            _ => Err(format!(
                "a MongoDB source's {name} is text or a declared secret"
            )),
        }
    }

    async fn value(&self, asked: &Asked) -> Result<String, Raised> {
        match self {
            Self::Written(text) => Ok(text.clone()),
            Self::Secret(name) => secret::get(name, asked).await,
        }
    }
}

/// What a client was made with: one made with other values (a rotated secret) is made again.
#[derive(Clone, PartialEq, Eq)]
struct Reached {
    address: String,
    username: Option<String>,
    password: Option<String>,
}

pub struct Source {
    address: Given,
    /// The port beside a host name; None: the driver's own (27017).
    port: Option<u16>,
    username: Option<Given>,
    password: Option<Given>,
    app_name: String,
    tables: Vec<Table>,
    client: Mutex<Option<(Reached, Client)>>,
}

fn optional(value: Option<&Value<'static>>, name: &str) -> Result<Option<Given>, String> {
    match value {
        None => Err(format!("a MongoDB source's operations give its {name}")),
        Some(Value::Null) => Ok(None),
        Some(given) => Given::read(given, name).map(Some),
    }
}

impl Source {
    /// The source the operations `value` give (code_source.operations).
    pub fn read(value: &Value<'static>) -> Result<Self, String> {
        let address = Given::read(
            value
                .get("address")
                .ok_or("a MongoDB source's operations give its address")?,
            "address",
        )?;
        // A port of none, and a port 0, is the driver's own, as the native reader's client is
        // made (provisa/mongodb/fetch.py, MongoConnection.build).
        let port = match value.get("port") {
            Some(Value::Null) | Some(Value::Int(0)) => None,
            Some(Value::Int(port)) => {
                Some(u16::try_from(*port).map_err(|_| format!("a MongoDB port is not {port}"))?)
            }
            _ => return Err("a MongoDB source's operations give its port".into()),
        };
        let Some(Value::Map(tables)) = value.get("tables") else {
            return Err("a MongoDB source's operations give its tables".into());
        };
        let mut read = Vec::with_capacity(tables.len());
        for (name, table) in tables {
            let Some(Value::Map(columns)) = table.get("columns") else {
                return Err("a MongoDB table gives its columns".into());
            };
            let mut held = Vec::with_capacity(columns.len());
            for (column, how) in columns {
                let path = how
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("a MongoDB column gives its path")?;
                let decoding = how
                    .get("decoding")
                    .and_then(Value::as_str)
                    .ok_or("a MongoDB column gives its decoding")?;
                held.push(Column {
                    name: String::from_utf8_lossy(column).into_owned(),
                    path: path.split('.').map(str::to_owned).collect(),
                    decoding: Decoding::named(decoding)?,
                });
            }
            read.push(Table {
                name: String::from_utf8_lossy(name).into_owned(),
                columns: held,
            });
        }
        Ok(Self {
            address,
            port,
            username: optional(value.get("username"), "username")?,
            password: optional(value.get("password"), "password")?,
            app_name: value
                .get("app_name")
                .and_then(Value::as_str)
                .ok_or("a MongoDB source's operations give its app_name")?
                .to_owned(),
            tables: read,
            client: Mutex::new(None),
        })
    }

    pub fn is_table(&self, name: &str) -> bool {
        self.tables.iter().any(|t| t.name == name)
    }

    /// Where the source is reached and as whom now: each declared secret read from Provisa now.
    async fn reached(&self, asked: &Asked) -> Result<Reached, Raised> {
        let username = match &self.username {
            Some(given) => Some(given.value(asked).await?),
            None => None,
        };
        let password = match &self.password {
            Some(given) => Some(given.value(asked).await?),
            None => None,
        };
        Ok(Reached {
            address: self.address.value(asked).await?,
            username,
            password,
        })
    }

    async fn options(&self, reached: &Reached) -> Result<ClientOptions, Raised> {
        let mut options = if SCHEMES.iter().any(|s| reached.address.starts_with(s)) {
            if self.port.is_some() {
                return Err(Raised::value(
                    "the MongoDB source's host is a connection string, which carries its hosts \
                     and ports; leave the port empty",
                ));
            }
            // The connection string carries its own topology, TLS and authentication options
            // (authSource, its database): the user is written into it, as pymongo reads a string
            // given a username beside it (provisa/mongodb/fetch.py).
            let mut options = ClientOptions::parse(with_user(&reached.address, reached))
                .await
                .map_err(failed)?;
            if let Some(credential) = options.credential.as_mut() {
                credential.password.clone_from(&reached.password);
            }
            return Ok(self.named(options));
        } else {
            // A host and port are reached as given, never as the server names itself (the
            // native reader's directConnection, provisa/mongodb/fetch.py).
            let mut options = ClientOptions::default();
            options.hosts = vec![ServerAddress::Tcp {
                host: reached.address.clone(),
                port: self.port,
            }];
            options.direct_connection = Some(true);
            options
        };
        if let Some(username) = &reached.username {
            if options.credential.is_some() {
                return Err(Raised::value(
                    "the MongoDB source's connection string names a user of its own beside its \
                     username",
                ));
            }
            let mut credential = Credential::default();
            credential.username = Some(username.clone());
            credential.password.clone_from(&reached.password);
            options.credential = Some(credential);
        }
        Ok(self.named(options))
    }

    /// `options` naming this source's application, choosing its server within the read's time.
    fn named(&self, mut options: ClientOptions) -> ClientOptions {
        options.app_name = Some(self.app_name.clone());
        options.server_selection_timeout = Some(SELECTION);
        options
    }

    /// The client every call reads with, made again when what it was made with has changed.
    async fn client(&self, asked: &Asked) -> Result<Client, Raised> {
        let reached = self.reached(asked).await?;
        let mut held = self.client.lock().await;
        if let Some((made_with, client)) = held.as_ref() {
            if *made_with == reached {
                return Ok(client.clone());
            }
        }
        let client = Client::with_options(self.options(&reached).await?).map_err(failed)?;
        *held = Some((reached, client.clone()));
        Ok(client)
    }

    /// The batches of the table `name`'s read: its find the one `context` gives, each batch of
    /// documents a batch of `schema`, received as the cursor answers them. Dropping the receiver
    /// drops the cursor.
    pub async fn pages(
        &self,
        name: &str,
        context: &Value<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Result<mpsc::Receiver<Result<RecordBatch, Raised>>, Raised> {
        let table = self.tables.iter().find(|t| t.name == name).ok_or_else(|| {
            Raised::new("LookupError", format!("the code has no function {name}"))
        })?;
        let given = context.get("find").and_then(Value::as_str).ok_or_else(|| {
            Raised::value(format!(
                "{name}: a MongoDB read is given its compiled find in its context"
            ))
        })?;
        let find = Find::read(name, given)?;
        let columns = schema
            .fields()
            .iter()
            .map(|field| {
                table
                    .columns
                    .iter()
                    .find(|c| c.name == *field.name())
                    .map(|c| (c.path.clone(), c.decoding))
                    .ok_or_else(|| Raised::value(format!("{name} has no column {}", field.name())))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let client = self.client(asked).await?;
        let (sent, received) = mpsc::channel(WAITING);
        tokio::spawn(find.run(client, schema, columns, sent));
        Ok(received)
    }
}

fn failed(error: mongodb::error::Error) -> Raised {
    Raised::new("PyMongoError", error.to_string())
}

/// The find of one read, as the query compiler wrote it.
struct Find {
    database: String,
    collection: String,
    filter: Document,
    projection: Document,
    sort: Option<Document>,
    limit: Option<i64>,
}

fn document(name: &str, part: &str, value: &serde_json::Value) -> Result<Document, Raised> {
    match Bson::try_from(value.clone()) {
        Ok(Bson::Document(document)) => Ok(document),
        Ok(_) => Err(Raised::value(format!(
            "{name}: a find's {part} is a document"
        ))),
        Err(e) => Err(Raised::value(format!(
            "{name}: a find's {part} is not Extended JSON: {e}"
        ))),
    }
}

impl Find {
    fn read(name: &str, given: &str) -> Result<Self, Raised> {
        let find: serde_json::Value = serde_json::from_str(given)
            .map_err(|e| Raised::value(format!("{name}: its find is not JSON: {e}")))?;
        let text = |part: &str| {
            find.get(part)
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
                .ok_or_else(|| Raised::value(format!("{name}: a find names its {part}")))
        };
        let part = |part: &str| {
            find.get(part)
                .ok_or_else(|| Raised::value(format!("{name}: a find gives its {part}")))
        };
        let mut sort = Document::new();
        let Some(keys) = part("sort")?.as_array() else {
            return Err(Raised::value(format!("{name}: a find's sort is a list")));
        };
        for key in keys {
            match key.as_array().map(Vec::as_slice) {
                Some([serde_json::Value::String(path), serde_json::Value::Number(way)]) => {
                    let way = way.as_i64().ok_or_else(|| {
                        Raised::value(format!("{name}: a sort key's direction is 1 or -1"))
                    })?;
                    sort.insert(path.clone(), Bson::Int32(if way < 0 { -1 } else { 1 }));
                }
                _ => {
                    return Err(Raised::value(format!(
                        "{name}: a sort key is [path, 1 or -1]"
                    )))
                }
            }
        }
        let limit = match part("limit")? {
            serde_json::Value::Null => None,
            given => Some(
                given
                    .as_i64()
                    .ok_or_else(|| Raised::value(format!("{name}: a find's limit is a number")))?,
            ),
        };
        Ok(Self {
            database: text("database")?,
            collection: text("collection")?,
            filter: document(name, "filter", part("filter")?)?,
            projection: document(name, "projection", part("projection")?)?,
            sort: (!sort.is_empty()).then_some(sort),
            limit,
        })
    }

    async fn run(
        self,
        client: Client,
        schema: Arc<Schema>,
        columns: Vec<(Vec<String>, Decoding)>,
        sent: mpsc::Sender<Result<RecordBatch, Raised>>,
    ) {
        let collection = client
            .database(&self.database)
            .collection::<Document>(&self.collection);
        let mut find = collection
            .find(self.filter)
            .projection(self.projection)
            .batch_size(u32::try_from(BATCH).expect("a batch's rows fit a u32"));
        if let Some(sort) = self.sort {
            find = find.sort(sort);
        }
        if let Some(limit) = self.limit {
            find = find.limit(limit);
        }
        let mut cursor = tokio::select! {
            cursor = find => match cursor {
                Ok(cursor) => cursor,
                Err(error) => {
                    let _ = sent.send(Err(failed(error))).await;
                    return;
                }
            },
            () = sent.closed() => return, // the call is gone before the find was answered
        };
        let mut documents = Vec::with_capacity(BATCH);
        loop {
            let more = tokio::select! {
                more = cursor.advance() => more,
                () = sent.closed() => return, // the call is gone: the cursor is dropped, killed
            };
            match more {
                Ok(true) => match cursor.deserialize_current() {
                    Ok(document) => documents.push(document),
                    Err(error) => {
                        let _ = sent.send(Err(failed(error))).await;
                        return;
                    }
                },
                Ok(false) => break,
                Err(error) => {
                    let _ = sent.send(Err(failed(error))).await;
                    return;
                }
            }
            if documents.len() == BATCH {
                let read = batch(&schema, &columns, &documents);
                documents.clear();
                let failed = read.is_err();
                if sent.send(read).await.is_err() || failed {
                    return;
                }
            }
        }
        if !documents.is_empty() {
            let _ = sent.send(batch(&schema, &columns, &documents)).await;
        }
    }
}

/// The value at `path` in `document`; None where a part is missing or is not a document.
fn at<'d>(document: &'d Document, path: &[String]) -> Option<&'d Bson> {
    let (last, parents) = path.split_last()?;
    let mut node = document;
    for part in parents {
        match node.get(part) {
            Some(Bson::Document(inner)) => node = inner,
            _ => return None,
        }
    }
    node.get(last)
}

fn refused(value: &Bson, to: &str) -> Raised {
    Raised::new(
        "ArrowInvalid",
        format!("a MongoDB value {value} is not a {to}"),
    )
}

/// A value as relaxed Extended JSON text.
fn json_text(value: &Bson) -> String {
    value.clone().into_relaxed_extjson().to_string()
}

/// A double as Python's `str` writes it.
fn float_text(value: f64) -> Result<String, Raised> {
    Ok(python::utf8(&python::str_of(&Value::Float(value)))?.to_owned())
}

/// A value as a text column reads it: a string as it is, a scalar as its text, an ObjectId as
/// its hex, an instant as its ISO 8601 UTC time, anything else as relaxed Extended JSON.
fn text(value: &Bson) -> Result<String, Raised> {
    Ok(match value {
        Bson::String(text) => text.clone(),
        Bson::Int32(i) => i.to_string(),
        Bson::Int64(i) => i.to_string(),
        Bson::Double(f) => float_text(*f)?,
        Bson::Decimal128(d) => d.to_string(),
        Bson::Boolean(b) => b.to_string(),
        Bson::ObjectId(id) => id.to_hex(),
        Bson::DateTime(at) => at
            .try_to_rfc3339_string()
            .map_err(|e| Raised::new("ArrowInvalid", e.to_string()))?,
        other => json_text(other),
    })
}

enum Builder {
    Text(StringBuilder),
    Integer(Int64Builder),
    Double(Float64Builder),
    Boolean(BooleanBuilder),
    Date(Date32Builder),
    Timestamp(TimestampMicrosecondBuilder),
}

const DAY_MS: i64 = 86_400_000;
/// 2^63, exact as a double: the doubles in -2^63..2^63 are i64s.
const I64_SPAN: f64 = 9_223_372_036_854_775_808.0;

impl Builder {
    fn of(data_type: &DataType) -> Result<Self, Raised> {
        Ok(match data_type {
            DataType::Utf8 => Self::Text(StringBuilder::new()),
            DataType::Int64 => Self::Integer(Int64Builder::new()),
            DataType::Float64 => Self::Double(Float64Builder::new()),
            DataType::Boolean => Self::Boolean(BooleanBuilder::new()),
            DataType::Date32 => Self::Date(Date32Builder::new()),
            DataType::Timestamp(TimeUnit::Microsecond, zone) => {
                Self::Timestamp(TimestampMicrosecondBuilder::new().with_timezone_opt(zone.clone()))
            }
            other => {
                return Err(Raised::new(
                    "TypeError",
                    format!("a MongoDB value is made for no {other} field"),
                ))
            }
        })
    }

    fn null(&mut self) {
        match self {
            Self::Text(b) => b.append_null(),
            Self::Integer(b) => b.append_null(),
            Self::Double(b) => b.append_null(),
            Self::Boolean(b) => b.append_null(),
            Self::Date(b) => b.append_null(),
            Self::Timestamp(b) => b.append_null(),
        }
    }

    fn append(&mut self, value: Option<&Bson>, decoding: Decoding) -> Result<(), Raised> {
        let value = match value {
            None | Some(Bson::Null | Bson::Undefined) => {
                self.null();
                return Ok(());
            }
            Some(value) => value,
        };
        match self {
            Self::Text(b) => match (decoding, value) {
                (Decoding::Json, _) => b.append_value(json_text(value)),
                (Decoding::Decimal, Bson::Decimal128(_) | Bson::Int32(_) | Bson::Int64(_)) => {
                    b.append_value(text(value)?);
                }
                (Decoding::Decimal, Bson::Double(f)) => b.append_value(float_text(*f)?),
                (Decoding::Decimal, _) => return Err(refused(value, "decimal")),
                _ => b.append_value(text(value)?),
            },
            Self::Integer(b) => match value {
                Bson::Int32(i) => b.append_value(i64::from(*i)),
                Bson::Int64(i) => b.append_value(*i),
                // A whole double is the integer it holds (2^63 itself is no i64).
                Bson::Double(f) if f.fract() == 0.0 && (-I64_SPAN..I64_SPAN).contains(f) => {
                    b.append_value(*f as i64);
                }
                _ => return Err(refused(value, "64-bit integer")),
            },
            Self::Double(b) => match value {
                Bson::Double(f) => b.append_value(*f),
                Bson::Int32(i) => b.append_value(f64::from(*i)),
                Bson::Int64(i) => b.append_value(*i as f64),
                Bson::Decimal128(d) => b.append_value(
                    d.to_string()
                        .parse()
                        .map_err(|_| refused(value, "double"))?,
                ),
                _ => return Err(refused(value, "double")),
            },
            Self::Boolean(b) => match value {
                Bson::Boolean(v) => b.append_value(*v),
                _ => return Err(refused(value, "boolean")),
            },
            Self::Date(b) => match value {
                Bson::DateTime(at) => {
                    let day = at.timestamp_millis().div_euclid(DAY_MS);
                    b.append_value(i32::try_from(day).map_err(|_| refused(value, "date"))?);
                }
                _ => return Err(refused(value, "date")),
            },
            Self::Timestamp(b) => match value {
                Bson::DateTime(at) => b.append_value(
                    at.timestamp_millis()
                        .checked_mul(1000)
                        .ok_or_else(|| refused(value, "timestamp"))?,
                ),
                _ => return Err(refused(value, "timestamp")),
            },
        }
        Ok(())
    }

    fn finish(&mut self) -> ArrayRef {
        match self {
            Self::Text(b) => Arc::new(b.finish()),
            Self::Integer(b) => Arc::new(b.finish()),
            Self::Double(b) => Arc::new(b.finish()),
            Self::Boolean(b) => Arc::new(b.finish()),
            Self::Date(b) => Arc::new(b.finish()),
            Self::Timestamp(b) => Arc::new(b.finish()),
        }
    }
}

/// A batch of `schema` from `documents`: each field the value at its column's path.
fn batch(
    schema: &Arc<Schema>,
    columns: &[(Vec<String>, Decoding)],
    documents: &[Document],
) -> Result<RecordBatch, Raised> {
    let mut builders = schema
        .fields()
        .iter()
        .map(|f| Builder::of(f.data_type()))
        .collect::<Result<Vec<_>, _>>()?;
    for document in documents {
        for (builder, (path, decoding)) in builders.iter_mut().zip(columns) {
            builder.append(at(document, path), *decoding)?;
        }
    }
    let arrays: Vec<ArrayRef> = builders.iter_mut().map(Builder::finish).collect();
    let options = RecordBatchOptions::new().with_row_count(Some(documents.len()));
    RecordBatch::try_new_with_options(schema.clone(), arrays, &options)
        .map_err(|e| Raised::new("ArrowInvalid", e.to_string()))
}

/// A connection string (`address`, which starts with one of [`SCHEMES`]) with the source's
/// username written into it, percent-encoded, its password left to the credential: as given where
/// the source names no username. A string naming a user of its own is refused at its save
/// (provisa/mongodb/code_source.py).
fn with_user(address: &str, reached: &Reached) -> String {
    match (&reached.username, address.split_once("://")) {
        (Some(username), Some((scheme, rest))) => {
            format!("{scheme}://{}@{rest}", percent_encoded(username))
        }
        _ => address.to_owned(),
    }
}

/// `text` with each byte but an unreserved one (RFC 3986) percent-encoded.
fn percent_encoded(text: &str) -> String {
    text.bytes()
        .map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' => {
                (b as char).to_string()
            }
            _ => format!("%{b:02X}"),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use arrow::array::{Array, Date32Array, Float64Array, Int64Array, StringArray};
    use arrow::datatypes::Field;
    use mongodb::bson::{doc, oid::ObjectId, DateTime};

    fn path(p: &str) -> Vec<String> {
        p.split('.').map(str::to_owned).collect()
    }

    #[test]
    fn a_value_is_read_at_its_path() {
        let document = doc! {"a": {"b": {"c": 3}}, "list": [{"b": 1}]};
        assert_eq!(at(&document, &path("a.b.c")), Some(&Bson::Int32(3)));
        assert_eq!(at(&document, &path("a.x")), None);
        // A path through an array of documents reads no value, as the native reader's does.
        assert_eq!(at(&document, &path("list.b")), None);
    }

    #[test]
    fn each_column_is_typed_as_the_schema_types_it() {
        let id = ObjectId::parse_str("64b7f0c2a1b2c3d4e5f60718").unwrap();
        let documents = vec![
            doc! {"_id": id, "n": 5_i64, "price": 2.5, "tier": {"name": "gold"},
            "day": DateTime::from_millis(86_400_000 * 2 + 5), "tags": ["a", "b"]},
            doc! {"_id": "plain", "n": 7.0, "price": 3_i32},
        ];
        let schema = Arc::new(Schema::new(vec![
            Field::new("id", DataType::Utf8, true),
            Field::new("n", DataType::Int64, true),
            Field::new("price", DataType::Float64, true),
            Field::new("tier", DataType::Utf8, true),
            Field::new("day", DataType::Date32, true),
            Field::new("tags", DataType::Utf8, true),
        ]));
        let columns = vec![
            (path("_id"), Decoding::Text),
            (path("n"), Decoding::Integer),
            (path("price"), Decoding::Double),
            (path("tier.name"), Decoding::Text),
            (path("day"), Decoding::Date),
            (path("tags"), Decoding::Text),
        ];
        let read = batch(&schema, &columns, &documents).unwrap();
        let text = |i: usize| {
            read.column(i)
                .as_any()
                .downcast_ref::<StringArray>()
                .unwrap()
                .clone()
        };
        assert_eq!(text(0).value(0), "64b7f0c2a1b2c3d4e5f60718");
        assert_eq!(text(0).value(1), "plain");
        let n = read
            .column(1)
            .as_any()
            .downcast_ref::<Int64Array>()
            .unwrap();
        assert_eq!((n.value(0), n.value(1)), (5, 7));
        let price = read
            .column(2)
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        assert_eq!((price.value(0), price.value(1)), (2.5, 3.0));
        assert_eq!(text(3).value(0), "gold");
        assert!(text(3).is_null(1));
        let day = read
            .column(4)
            .as_any()
            .downcast_ref::<Date32Array>()
            .unwrap();
        assert_eq!(day.value(0), 2);
        assert!(day.is_null(1));
        assert_eq!(text(5).value(0), r#"["a","b"]"#);
    }

    #[test]
    fn a_value_of_another_type_is_refused_by_name() {
        let schema = Arc::new(Schema::new(vec![Field::new("n", DataType::Int64, true)]));
        let refused = batch(
            &schema,
            &[(path("n"), Decoding::Integer)],
            &[doc! {"n": "five"}],
        )
        .unwrap_err();
        assert_eq!(refused.kind, "ArrowInvalid");
        assert!(refused.text.contains("five"), "{}", refused.text);
        let fraction = batch(
            &schema,
            &[(path("n"), Decoding::Integer)],
            &[doc! {"n": 1.5}],
        );
        assert!(fraction.is_err());
    }

    #[test]
    fn a_find_is_read_from_its_extended_json() {
        let given = r#"{"database": "shop", "collection": "orders",
            "filter": {"n": {"$gt": {"$numberLong": "5"}},
                       "at": {"$lt": {"$date": {"$numberLong": "1000"}}}},
            "projection": {"n": 1, "_id": 0}, "sort": [["n", -1]], "limit": 3}"#;
        let find = Find::read("orders", given).unwrap();
        assert_eq!(
            (find.database.as_str(), find.collection.as_str()),
            ("shop", "orders")
        );
        assert_eq!(
            find.filter,
            doc! {"n": {"$gt": 5_i64}, "at": {"$lt": DateTime::from_millis(1000)}}
        );
        assert_eq!(find.projection, doc! {"n": 1, "_id": 0});
        assert_eq!(find.sort, Some(doc! {"n": -1}));
        assert_eq!(find.limit, Some(3));
    }

    #[test]
    fn a_find_with_no_order_or_limit_sends_none() {
        let given = r#"{"database": "d", "collection": "c", "filter": {},
            "projection": {"_id": 1}, "sort": [], "limit": null}"#;
        let find = Find::read("c", given).unwrap();
        assert_eq!((find.sort, find.limit), (None, None));
    }

    #[test]
    fn the_operations_are_read_with_their_secrets_named() {
        let operations = crate::value::parse(
            br#"{"type": "mongodb", "address": {"$secret": "address"}, "port": null,
                "username": "reader", "password": {"$secret": "credential"},
                "app_name": "Provisa/test",
                "tables": {"orders": {"database": "shop", "collection": "orders",
                    "columns": {"tier": {"path": "customer.tier", "decoding": "text"}}}}}"#,
        )
        .unwrap()
        .owned();
        let source = Source::read(&operations).unwrap();
        assert!(source.is_table("orders"));
        assert!(!source.is_table("other"));
        assert!(matches!(source.address, Given::Secret(ref n) if n == "address"));
        assert!(matches!(source.password, Some(Given::Secret(ref n)) if n == "credential"));
        assert_eq!(source.port, None);
        assert_eq!(source.tables[0].columns[0].path, path("customer.tier"));
    }

    #[tokio::test]
    async fn a_connection_string_keeps_its_auth_source_beside_the_username() {
        let reached = Reached {
            address: "mongodb://db.local:27017/shop?authSource=admin".into(),
            username: Some("re ader@x".into()),
            password: Some("p@ss".into()),
        };
        let written = with_user(&reached.address, &reached);
        assert_eq!(
            written,
            "mongodb://re%20ader%40x@db.local:27017/shop?authSource=admin"
        );
        let options = ClientOptions::parse(written).await.unwrap();
        let credential = options.credential.unwrap();
        assert_eq!(credential.username.as_deref(), Some("re ader@x"));
        assert_eq!(credential.source.as_deref(), Some("admin"));
    }
}
