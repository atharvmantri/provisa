// The source a worker serves: an OpenAPI source's or a remote GraphQL source's, as the type of the
// operations it is given names it.

use std::sync::Arc;

use arrow::array::RecordBatch;
use arrow::datatypes::Schema;
use tokio::sync::mpsc;

use crate::document::Document;
use crate::druid;
use crate::elasticsearch;
use crate::graphql;
use crate::openapi::{self, Read};
use crate::python::Raised;
use crate::secret::Asked;
use crate::sparql;
use crate::trino;
use crate::value::{Map, Value};

pub enum Source {
    OpenApi(openapi::Source),
    Graphql(graphql::Source),
    /// REQ-2486: its table reads are paged to the caller as they come (host.rs).
    Trino(trino::Source),
    /// REQ-2487: likewise.
    Elasticsearch(elasticsearch::Source),
    /// REQ-2491: its table reads are sent to the caller in batches as the broker answers.
    Druid(druid::Source),
    /// REQ-2491: each read its compiled query, answered whole.
    Sparql(sparql::Source),
}

/// The batches of a table read sent as they come (host.rs).
pub type Pages = mpsc::Receiver<Result<RecordBatch, Raised>>;

impl Source {
    /// The source of the operations `value`: refused, with why, when they are not a source's.
    pub fn read(value: &Value<'static>) -> Result<Self, String> {
        match value.get("type").and_then(Value::as_str) {
            Some("graphql_remote") => graphql::Source::read(value).map(Self::Graphql),
            Some("trino") => trino::Source::read(value).map(Self::Trino),
            Some("elasticsearch") => elasticsearch::Source::read(value).map(Self::Elasticsearch),
            Some("druid") => druid::Source::read(value).map(Self::Druid),
            Some("sparql") => sparql::Source::read(value).map(Self::Sparql),
            _ => {
                Document::read(value).map(|document| Self::OpenApi(openapi::Source::new(document)))
            }
        }
    }

    pub fn is_table(&self, name: &str) -> bool {
        match self {
            Self::OpenApi(source) => source.is_table(name),
            Self::Graphql(source) => source.is_table(name),
            Self::Trino(source) => source.is_table(name),
            Self::Elasticsearch(source) => source.is_table(name),
            Self::Druid(source) => source.is_table(name),
            Self::Sparql(source) => source.is_table(name),
        }
    }

    /// REQ-2486, REQ-2487, REQ-2491: the table `name`'s read as batches sent as they come, for a
    /// source whose reads are paged to the caller (Trino's, Elasticsearch's, Druid's), each never
    /// read whole first; None for another, whose reads are its `table`'s.
    pub async fn pages(
        &self,
        name: &str,
        context: &Value<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Option<Result<Pages, Raised>> {
        match self {
            Self::Trino(source) => Some(source.pages(name, context, schema, asked).await),
            Self::Elasticsearch(source) => Some(source.pages(name, context, schema, asked).await),
            Self::Druid(source) => Some(source.pages(name, context, schema).await),
            // A SPARQL read is its compiled query, answered whole by its `table`.
            Self::OpenApi(_) | Self::Graphql(_) | Self::Sparql(_) => None,
        }
    }

    pub fn is_command(&self, name: &str) -> bool {
        match self {
            Self::OpenApi(source) => source.is_command(name),
            Self::Graphql(source) => source.is_command(name),
            Self::Trino(_) | Self::Elasticsearch(_) | Self::Druid(_) | Self::Sparql(_) => false,
        }
    }

    fn served_by_pages(name: &str) -> Raised {
        Raised::new("LookupError", format!("the code has no function {name}"))
    }

    /// A table's rows; a loader's call when `keys` are given. `context` is the read's: the
    /// statement's conditions a GraphQL read pushes its key filter from.
    pub async fn table(
        &self,
        name: &str,
        inputs: Map<'static>,
        keys: Option<&Map<'static>>,
        context: &Value<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Result<Read, Raised> {
        match self {
            Self::OpenApi(source) => source.table(name, inputs, keys, schema, asked).await,
            Self::Graphql(source) => {
                source
                    .table(name, inputs, keys, context, schema, asked)
                    .await
            }
            // A Trino, Elasticsearch or Druid table's rows are paged to the caller (host.rs), never
            // read whole here.
            Self::Trino(_) | Self::Elasticsearch(_) | Self::Druid(_) => {
                Err(Self::served_by_pages(name))
            }
            Self::Sparql(source) => source.table(name, context, schema, asked).await,
        }
    }

    pub async fn query(
        &self,
        name: &str,
        given: Map<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Result<Read, Raised> {
        match self {
            Self::OpenApi(source) => source.query(name, given, schema, asked).await,
            Self::Graphql(source) => source.query(name, given, schema, asked).await,
            Self::Trino(_) | Self::Elasticsearch(_) | Self::Druid(_) | Self::Sparql(_) => {
                Err(Self::served_by_pages(name))
            }
        }
    }

    pub async fn command(
        &self,
        name: &str,
        given: Map<'static>,
        asked: &Asked,
    ) -> Result<Value<'static>, Raised> {
        match self {
            Self::OpenApi(source) => source.command(name, given, asked).await,
            Self::Graphql(source) => source.command(name, given, asked).await,
            Self::Trino(_) | Self::Elasticsearch(_) | Self::Druid(_) | Self::Sparql(_) => {
                Err(Self::served_by_pages(name))
            }
        }
    }

    /// A command whose answer is rows of a schema: a remote GraphQL mutation answering a table's.
    pub async fn command_rows(
        &self,
        name: &str,
        given: Map<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Result<Read, Raised> {
        match self {
            Self::OpenApi(_)
            | Self::Trino(_)
            | Self::Elasticsearch(_)
            | Self::Druid(_)
            | Self::Sparql(_) => Err(Self::served_by_pages(name)),
            Self::Graphql(source) => source.command_rows(name, given, schema, asked).await,
        }
    }
}
