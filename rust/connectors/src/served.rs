// The source a worker serves: an OpenAPI, remote GraphQL, Trino or Qdrant source's, as the type of the
// operations it is given names it.

use std::sync::Arc;

use arrow::datatypes::Schema;

use crate::document::Document;
use crate::graphql;
use crate::qdrant;
use crate::openapi::{self, Read};
use crate::python::Raised;
use crate::secret::Asked;
use crate::trino;
use crate::value::{Map, Value};

/// A paged read's batches, received as its source answers them.
pub type Pages = tokio::sync::mpsc::Receiver<Result<arrow::array::RecordBatch, Raised>>;

pub enum Source {
    OpenApi(openapi::Source),
    Graphql(graphql::Source),
    /// REQ-2486: its table reads are paged to the caller as they come (host.rs).
    Trino(trino::Source),
    /// REQ-2491: likewise, each page of points as the scroll answers it.
    Qdrant(qdrant::Source),
}

impl Source {
    /// The source of the operations `value`: refused, with why, when they are not a source's.
    pub fn read(value: &Value<'static>) -> Result<Self, String> {
        match value.get("type").and_then(Value::as_str) {
            Some("graphql_remote") => graphql::Source::read(value).map(Self::Graphql),
            Some("trino") => trino::Source::read(value).map(Self::Trino),
            Some("qdrant") => qdrant::Source::read(value).map(Self::Qdrant),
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
            Self::Qdrant(source) => source.is_table(name),
        }
    }

    pub fn is_command(&self, name: &str) -> bool {
        match self {
            Self::OpenApi(source) => source.is_command(name),
            Self::Graphql(source) => source.is_command(name),
            Self::Trino(_) | Self::Qdrant(_) => false,
        }
    }

    /// REQ-2486, REQ-2491: the batches of a table read sent as they come, for a source whose
    /// reads are paged (Trino, Qdrant); None for another, whose rows are read by `table`.
    pub async fn pages(
        &self,
        name: &str,
        context: &Value<'static>,
        schema: Arc<Schema>,
        asked: &Asked,
    ) -> Option<Result<Pages, Raised>> {
        match self {
            Self::Trino(source) => Some(source.pages(name, context, schema, asked).await),
            Self::Qdrant(source) => Some(source.pages(name, context, schema, asked).await),
            Self::OpenApi(_) | Self::Graphql(_) => None,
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
            // A Trino or Qdrant table's rows are paged to the caller (host.rs), never read
            // whole here.
            Self::Trino(_) | Self::Qdrant(_) => Err(Self::served_by_pages(name)),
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
            Self::Trino(_) | Self::Qdrant(_) => Err(Self::served_by_pages(name)),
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
            Self::Trino(_) | Self::Qdrant(_) => Err(Self::served_by_pages(name)),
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
            Self::OpenApi(_) | Self::Trino(_) | Self::Qdrant(_) => Err(Self::served_by_pages(name)),
            Self::Graphql(source) => source.command_rows(name, given, schema, asked).await,
        }
    }
}
