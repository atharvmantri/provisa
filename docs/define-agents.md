# Define an Agent

An agent is a chat set up for one subject. You give it a domain, instructions, the commands it may call and the results it should return. People open its page and ask questions. A program can call it like any other command.

An agent grants no access to data. Each person reads through it only what their own roles already allow, and a domain or command they can't use is left out of what the agent offers them.

## Start with the one Provisa ships

**Ask your data** is on the Agents page of every installation. It answers a question with a short summary and a chart or table. Below them you can see the query in each language and how the agent got there. Press Enter to ask, or Shift+Enter for a new line.

You can't change it, but **Copy** starts a new agent from it. That is often quicker than starting empty, because the copy already has a working page and instructions.

## Create one

Creating an agent needs the `agent_rw` right in the domain it will belong to. On the Agents page, choose **Agent** and fill in three things:

- **Name**, in lowercase letters, digits and underscores. It becomes part of the agent's address and can't be changed later.
- **Domain**, whose stewards own the agent.
- **Roles**, which decide who may use it.

Then edit the rest. The form has five parts, described below.

### Agent

The **purpose** is a sentence that tells people when to pick this agent, and the agent itself reads it too. **Other domains** widen the data it works in. **Featured commands** are the commands it can call; it calls no command you haven't listed here.

Turn on **Chat page** to give people somewhere to open it. Without a page, the agent is reached at its MCP address or called as a command. The opening message, the suggested questions and the [sites that may embed it](embedded-agents.md) are set here as well.

### Instructions

These are what the agent is told, after Provisa's own rules, and they can't remove those rules. Write them the way you would brief a new colleague. Say which figures matter and when to ask a question back.

A **skill** is a folder in the [Agent Skills format](https://agentskills.io/specification), with a `SKILL.md` that says when to use it. Add one when a task needs more detail than belongs in the general instructions.

### Steps

A new agent has one step, done by the model. The step uses your organization's model unless you name another provider and model for it.

An agent can also be a fixed list of steps that no model decides. Each step runs a query, calls a command, or fills figures into a text written once. It can use what the person gave with the question, a setting, or a value from an earlier step. Fixed steps suit a report that should be made the same way every time.

To get that list from a conversation that went well, send the conversation to `POST /admin/agent-definitions/<name>/plan`. The reply holds its steps. Read them, change what you need, and save them as the agent's. A plan is either one model step or a list of fixed ones; the two can't be mixed.

### Results and settings

A **result** is something the agent keeps up to date as people talk to it: rows, estimates, a text or an image. Describe what it holds and what should change it. If you declare no result, the agent answers in text.

Figures in a text result come from the rows they describe, so the sentence and the table beside it agree.

You can ask for values along with the question, such as a region or a date, and mark the ones that are required. A **setting** has a default that you control, or that each person can change for themselves.

### Page

Without a layout, Provisa draws a plain page from what the agent asks for and returns. Lay it out yourself by adding blocks, each a third, a half or the whole of the width. A live view beside the form shows the page with sample results.

| Blocks | What they show |
|---|---|
| Question box, suggested questions, domain picker, role picker, setting | What the person asks, and within what |
| Answer heading, text, table, chart, image, estimates | The results |
| Queries, how it was answered, steps | How the results were reached |
| Number, table, chart, entity record, graph | Data read when the page opens |
| Filter, button, heading, text for the person asking, conversation | The rest of the page |

A number, table or chart can draw a view, a metric or a query of its own in place of a result. It is read when the page opens, without calling a model, and with the reader's own rights. An entity record or graph shows the entity whose key is set on the page.

A **filter** sets a value for the page. The blocks that name it are read again with the new value, and the agent is told it with the next question. In a query of your own, write `$1`, `$2` where the values go. They are passed as parameters, and each one needs a default.

If you may edit the agent, you can also add an answer from the conversation to its page as a chart or a table. The page then reads the query behind that answer each time it opens.

## Use one

A page can show a conversation in two ways. **Results** shows what the agent has made, as it stands now. **Chat** shows the whole conversation, with the results as they were at each update. Open an earlier update to make its results current again. A side question leaves the results alone.

Each agent also has an address for MCP clients, copied from the Agents page:

```text
<your MCP address>/agents/<name>
```

A client connected there works within the agent's domains, with its instructions and skills. It decides for itself how closely it follows the instructions.

## Call one from a query or program

An agent is also a [command](commands.md), so SQL, Cypher, SPARQL, GraphQL, REST, gRPC and MCP can call it with no further setup. The question comes first, then the values it asks for:

```sql
SELECT * FROM sales_desk('Which regions missed their target last month?');
```

```cypher
CALL sales_desk('Which regions missed their target last month?', 'summary')
YIELD text
RETURN text
```

A call returns one result as rows. The last argument, `result`, says which, and the first declared result is returned when you leave it out.

The caller must be entitled to the agent, as on its page. A call has nobody present to confirm a change, so it only reads. Work that no person started, such as a scheduled refresh, can't call an agent.

One agent can call another that its form lists. All of them run as the person who started the first, inside its time limit and its budget. An agent that would end up calling itself is refused, and the message shows the circle.
