# The local server

`tridrake --serve` gives you a chat page in the browser, and lets other programs on this computer use the model: chat programs, editors, coding tools, your own scripts. It speaks three languages: OpenAI's chat completions, OpenAI's newer responses, and Anthropic's messages. A program made for one of these services usually needs only another address.

```powershell
scripts\tridrake.ps1 --serve
```

After about 20 seconds it prints the addresses. **To chat, open `http://127.0.0.1:8484` in your browser** ([more below](#the-chat-page)). For other programs:

| For programs made for | Base URL | Key | Model |
|---|---|---|---|
| OpenAI | `http://127.0.0.1:8484/v1` | any text | `qwen4-35b-a3b`, or any other name |
| Anthropic | `http://127.0.0.1:8484` | any text | the same |

For about a minute after that the CPU reads alone, which is slow for long texts; then NPU and GPU join.

Ctrl+C ends it. That takes up to a minute too, because NPU and GPU have to give back their memory. Please let it finish: a program killed while the NPU starts can leave it unusable until Windows restarts. The GPU writes, which is quiet and cool; `--mode long-context` lets the CPU write, for twice the power. It reads long texts 1.2 to 1.5 times as fast, unless the [graphics memory limit is raised](../README.md#more-graphics-memory-for-faster-reading): then both modes read about equally fast. Contexts above 262,144 tokens choose it by themselves if the limit is not raised or less than 33 GiB of memory are free. `--npu` keeps the GPU free for other programs, `--keep` sets the memory for waiting conversations, `--port` chooses another port, `--ctx` the length of the longest conversation (131,072 tokens here if you say nothing, at most 524,288). `--effort`, `--temp` and the other options for sampling are what counts when a program does not say what it wants.

## The chat page

Part of `tridrake.exe`; nothing has to be installed. Nothing is loaded from the internet and nothing sent there, unless you turn on [web search](#web-search) or start the server in a window: then TriDrake first asks GitHub [whether there is a newer version](../README.md#updates).

- **Attach** pictures, PDF, Word (.docx) and text files with the paper clip, by dropping them on the page, or by pasting. Your browser takes the text out of PDF and Word files, and they are not sent anywhere else. The model gets the text only, not the pictures in it: of Word files with headings, lists, tables and footnotes, of PDF files page by page. Tables and columns in PDF files can come out mixed up. Scanned pages have no text, and the page says so: attach pictures of those that matter. PDF files need Edge or Chrome 125, Firefox ESR, Safari 18 or a later version.
- **While a long text is read,** the page shows how far it is. Under each answer it says how fast TriDrake has read what was new and written the answer, thinking included.
- **How full the context is** stands at the top right, `10k / 131k` for example: everything TriDrake has to keep in mind, thinking included. Click on it for the exact number and for compacting.
- **Long chats are compacted automatically.** When a chat has almost filled the context (beyond 107,000 of 131,072 tokens, or 500,000 of 524,288), the model first writes a summary. From then on TriDrake gets the summary instead of the earlier messages, and the last question and answer word for word unless they are very long. In a test with 101,000 tokens of documents and source code this took 54 s, and the next question was answered from a context of 12,000 tokens. Details can get lost this way. All messages stay on the page, a line shows where the chat was compacted and what the summary says, and editing a message above that line goes back to before it. If the summary does not fit into the room that is left, nothing changes. You can also compact a chat yourself, or switch the automatic off.
- **Thinking** can be switched off or set to low, high and highest for the next message. The thinking is folded up above the answer.
- **Style** is in the settings (the gear at the bottom left). It sets the temperature, which is how freely the model chooses its words, from the next message on: precise (0.3), balanced (0.7) or creative (1.0). *Default* is what TriDrake was started with: 1.0, or what `--temp` says.
- **Stop** with the button or Esc. **Edit** an earlier message and send it again: it replaces everything after it. **Try again** gives another answer to the last one.
- **Instructions** for all new chats are in the settings.
- **Web search** is off until you turn it on, see below.
- **The chats are kept by your browser,** for this address, and nowhere else. Another browser, another port or a private window has its own; deleting the browser's data deletes them. `http://localhost:8484` leads to the same address, so that there is one list.
- Pictures in an answer are shown as links, because loading one would tell its server something about your chat. Formulas appear as the model writes them, in TeX.

### Web search

With the globe next to the paper clip, *Web search*, the model can search the web when it needs to: for recent events, or for facts that it is not sure of. The answer shows what it searched for and links to the pages found, and the model names its sources.

- **Who gets what:** your browser, not the server, sends the search queries to [Exa](https://exa.ai), a search service. Exa sees the queries and your internet address, and by its [privacy policy](https://exa.ai/privacy) it may use queries to train its models. **A query can contain something from the chat:** the model writes the queries by itself and sends them without asking you, and it knows your messages, files and pictures. It is told to leave out private details, but nothing makes sure of that. So leave web search off in chats with anything that must stay private. The page explains this before the first use, and `mcp.exa.ai` is the only address outside of TriDrake that the browser lets it reach.
- **No account is needed, but a key helps.** Without one, Exa allows only a few searches at a time; in our test on 28 December the fourth within half a minute was refused. The page then says so, and the model answers without. A minute later it works again. For more, [create a free key](https://dashboard.exa.ai/mcp-key) at Exa and enter it in the settings of the page.
- **It belongs to the chat,** and stays on for it and for new chats until you turn it off. What the model can do stands at the beginning of everything it reads, so if you turn web search on or off in the middle of a long chat, TriDrake reads the whole chat again with your next message.
- **At most eight searches for one answer,** of five pages each: about 1,500 tokens a search. What was found stays part of the chat until it is compacted.
- **Pages are written by strangers.** They can be wrong, and they can contain instructions meant for the model. It is told to ignore those, which is no guarantee. All it can do here is search again, but a page could try to get something from your chat into the next query. Look at the sources yourself when it matters.

## From other machines

As it starts, the server listens only inside this computer, so opening the port in the firewall is not enough. This lets other machines in your network use it, with a key that you choose:

```powershell
.\tridrake.exe --serve --host 0.0.0.0 --api-key <your key>
```

It prints the address for them, such as `http://192.168.1.23:8484`. There the same things work as above: the chat page, which asks for the key once, and both APIs, with the key in the place of "any text".

- **No key, no start.** Without `--api-key` TriDrake refuses `--host` and suggests a random key. A key has at least 8 characters.
- **Windows' firewall has to let them in.** Windows usually asks when TriDrake listens for the first time. Allow private networks only, and see that Windows treats your network at home as a private one.
- **The connection is not encrypted.** Everybody in the same network could read along. Never open the port to the internet in your router. From outside use a VPN, or an SSH tunnel: `ssh -L 8484:127.0.0.1:8484 <user>@<laptop>`. The tunnel needs neither `--host` nor a key.
- **One address only:** `--host 192.168.1.23` listens there and nowhere else, not even at 127.0.0.1.
- **In the settings file** the key does not show up in the list of running programs: `{ "host": "0.0.0.0", "api-key": "<your key>" }` in `tridrake.json`. A key also works without `--host`; then programs on this computer need it as well.
- The laptop does not fall asleep by itself while the server runs, but closing the lid may still send it to sleep. Then nobody can reach it.

## Try it from a script

```powershell
$body = @{ messages = @(@{ role = 'user'; content = 'Why is the sky blue?' }) } | ConvertTo-Json -Depth 5
(Invoke-RestMethod http://127.0.0.1:8484/v1/chat/completions -Method Post -ContentType 'application/json; charset=utf-8' -Body $body).choices[0].message.content
```

With the `openai` package for Python: `OpenAI(base_url="http://127.0.0.1:8484/v1", api_key="none")`, with `anthropic`: `Anthropic(base_url="http://127.0.0.1:8484", api_key="none")`.

## Coding tools

The model's name can be anything; `qwen4-35b-a3b` is used here. The tools need no account for this.

**Claude Code** takes the address from the environment:

```powershell
$env:ANTHROPIC_BASE_URL = 'http://127.0.0.1:8484'; $env:ANTHROPIC_API_KEY = 'none'; $env:ANTHROPIC_MODEL = 'qwen4-35b-a3b'; $env:ANTHROPIC_SMALL_FAST_MODEL = 'qwen4-35b-a3b'; $env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = '131072'
claude
```

The last one is what `--ctx` says. Without it Claude Code assumes a million tokens for a model it does not know, and does not shorten a long session in time.

**Codex:** in `%USERPROFILE%\.codex\config.toml`, then `codex`:

```toml
model = "qwen4-35b-a3b"
model_provider = "tridrake"
model_context_window = 131072

[model_providers.tridrake]
name = "TriDrake"
base_url = "http://127.0.0.1:8484/v1"
wire_api = "responses"
```

**OpenCode:** `opencode.json` in the project's folder, then `opencode`:

```json
{
    "$schema": "https://opencode.ai/config.json",
    "model": "tridrake/qwen4-35b-a3b",
    "provider": {
        "tridrake": {
            "npm": "@ai-sdk/openai-compatible",
            "name": "TriDrake",
            "options": { "baseURL": "http://127.0.0.1:8484/v1", "apiKey": "none" },
            "models": { "qwen4-35b-a3b": { "tool_call": true, "reasoning": true, "attachment": true, "modalities": { "input": ["text", "image"], "output": ["text"] }, "limit": { "context": 131072, "output": 32000 } } }
        }
    }
}
```

**VS Code** (1.151 or newer) needs no extension and no GitHub account. Press F1, choose *Chat: Manage Language Models*, then *Add Models* and *Custom Endpoint*; the key can be any text. VS Code then opens `chatLanguageModels.json`, where the entry should look like this:

```json
[
    {
        "name": "TriDrake",
        "vendor": "customendpoint",
        "apiKey": "none",
        "apiType": "chat-completions",
        "models": [
            {
                "id": "qwen4-35b-a3b", "name": "TriDrake", "url": "http://127.0.0.1:8484/v1/chat/completions",
                "toolCalling": true, "vision": true, "thinking": true, "maxInputTokens": 114000, "maxOutputTokens": 16000
            }
        ]
    }
]
```

If the chat asks you to sign in to GitHub, it uses the Copilot agent. These settings (F1, *Preferences: Open User Settings (JSON)*) choose the local one, and the last line lets your model write the titles too:

```json
"chat.defaultToCopilotHarness": false,
"chat.editor.preferCopilotHarness": false,
"chat.byokUtilityModelDefault": "mainAgent"
```

VS Code's makers have announced that the local agent goes in February 2027. Suggestions while you type are not part of this; they need an account.

All of them can look at pictures in the project; OpenCode only with `attachment` and `modalities` as above.

### Web search in coding tools

Once it runs, the server itself never goes to the internet. So a tool can search the web only if it does that itself, and not if it leaves the search to Anthropic's or OpenAI's servers.

| | Web search with TriDrake |
|---|---|
| **OpenCode** | Works, tested. Name the search service in `opencode.json`, next to `model`: `"websearch": { "provider": "exa" }`. Exa needs no account for a few searches at a time. Without this line OpenCode asks which service it should use, and `opencode run`, which cannot ask, gives up |
| **Claude Code** | Its WebSearch asks for Anthropic's own search. The server refuses that and tells the model so, but the model then spends time on other ways. Better switch it off: `claude --disallowedTools WebSearch`. Its WebFetch reads a page by itself, which we have not tested; it asks Anthropic first whether the address is safe |
| **Codex** | Offers only OpenAI's own search. The server leaves it out, so the model does not know about it |
| **VS Code** | Can read pages whose address it knows, but has no search |

All four can also get a search tool through an MCP server that you add to them. For the model that is a tool like any other; we have not tested one for searching.

What a search service gets to see, and that pages can contain instructions meant for the model, is the same as [on the chat page](#web-search). But here the model can also change files and start programs. So let the tool ask before it does that.

Give small, clear tasks: this is a model of 35 billion parameters on a laptop. It works through a small bug in about half a minute.

## What works

| | OpenAI, chat completions | OpenAI, responses | Anthropic |
|---|---|---|---|
| Answers | `POST /v1/chat/completions` | `POST /v1/responses` | `POST /v1/messages` |
| Piece by piece | `stream`, `stream_options.include_usage` | `stream` | `stream` |
| Pictures of the user and of tools | `image_url` | `input_image` | `image` |
| Tools | `tools`, `tool_choice`, `parallel_tool_calls` | the same, with groups (`namespace`) and tools with plain input (`custom`) | `tools` with an `input_schema`, `tool_choice` |
| Answer as JSON | `response_format` | `text.format` | `output_config.format` |
| Thinking | comes as `reasoning_content` | comes as a `reasoning` item, as its summary if one is asked for | comes as `thinking` blocks |
| How much thinking | `reasoning_effort` | `reasoning.effort` | `output_config.effort`, `thinking.type: disabled` |
| Length and end | `max_completion_tokens`, `max_tokens`, `stop` | `max_output_tokens` | `max_tokens`, `stop_sequences` |
| Choice of words | `temperature`, `top_p`, `top_k`, `seed` | `temperature`, `top_p` | `temperature`, `top_p`, `top_k` |
| Counting tokens | | | `POST /v1/messages/count_tokens` |
| How far the prompt is read | `return_progress`, as llama.cpp's server does it | | |
| How fast it was read and answered | `timings` at the end, as llama.cpp's server does it | | |
| Others | `GET /v1/models`, `GET /health` | the same | `GET /v1/models` |

**Prescribed JSON.** The model gets to read the schema, and only words that fit it can be chosen, so the answer always has the right form (unless the limit of tokens cuts it off). Thinking stays free, and if there are tools, the model may use one instead of answering.

The model knows four efforts: off, low, high, xhigh. `medium` becomes high.

**Pictures** need the picture encoder, a file of its own ([MODELS.md](MODELS.md#pictures)). PNG, JPEG, GIF (its first picture), BMP, TIFF and what else Windows can show, WebP if its extension is installed. They must be in the request itself, in base64: the server fetches nothing from the internet, so links are refused. A picture that a tool returns and that cannot be shown does not end the conversation: the model reads a remark in its place. `"detail": "low"` limits a picture to 256 tokens.

**Refused with an error,** because ignoring it would give a wrong answer: sound, videos and files, `n` above 1, `logprobs`, `logit_bias`, OpenAI's old `functions`, tools and MCP servers that OpenAI or Anthropic would run or call themselves, `compaction`, and starting the answer for the model. **Ignored:** penalties for repetition, `cache_control`, `metadata` and fields nobody knows.

**Responses:** the server keeps no answers, so `previous_response_id`, `conversation`, `item_reference` and `background` are refused: programs have to send the whole conversation, as with `store: false`. Tools that OpenAI runs itself, such as `web_search`, are left out without an error, because Codex always offers one ([more](#web-search-in-coding-tools)). The grammar of a `custom` tool is shown to the model, not enforced.

**Conversations kept by the server** (Anthropic's message threads, `thread`) are refused too. `client.beta.messages.tool_runner` of the `anthropic` package tries one first, takes the refusal and sends whole conversations from then on. The server's window then shows one line that begins with "refused"; that is normal. With `client.beta.messages.thread` you have to ask for this: `unsupported_request_behavior="continue_unthreaded"`.

## What to expect

- **One answer at a time.** Up to 32 more requests wait in a queue. Others hear at once that the server is busy (HTTP 503, Anthropic's programs 529), and most programs then try again by themselves. The same happens when the requests that wait, with the pixels of their pictures, need more than 2 GiB of memory. When a program closes its connection, its request ends: within a second while the answer is written, within a few while NPU and GPU read.
- **Several conversations in memory.** The next message of a conversation is read alone, also when others were answered in between: with two conversations of 107,800 and 61,300 tokens by turns, answers came after 0.4 to 0.7 s, while reading them had taken 124 and 67 s. Another answer to the same question, or a changed last message, goes back to the end of an earlier prompt instead of starting over.
- **Instructions are read once.** Coding tools begin every session, and every helper they start, with the same long text: descriptions of their tools and rules, 11,000 tokens with Claude Code. The server remembers the place where these end, if they are longer than 1,000 tokens, and the next session goes on from there. If the rules differ, in another project for example, the second session shows how much is shared, and the third profits.
- **Pictures** take one token for every 32 x 32 pixels, at most 2,116 (`--image-pieces` changes that, up to 4,096); larger ones are made smaller. A picture of 1920 x 1080 pixels is 2,040 tokens. Before the answer it takes 7 to 10 s: 4 to 6 on the GPU to encode it and about 3 to read it. The next question about it is answered after half a second. With `--npu` or `--cpu`, encoding takes about 10 or 23 s.
- **How many fit:** up to 4 GiB of waiting conversations, which `--keep` changes, and never so much that less than 3 GiB of memory stay free. A text of 30,000 tokens needs at most 0.6 GB, one of 130,000 tokens 1.8 GB, and much less while only short questions come in between. When there is no room, the ones go first that are quickest to read again and have waited longest. Conversations of less than 1,000 tokens are not kept, because reading them again takes less than two seconds.
- **The model's own words stay as they were.** Programs send the whole conversation every time, often without the thinking and with small changes in the white space. The server recognises its own answers and puts the original tokens back, thinking included. An answer that ended at a stop text, or that the program has changed, is read as the program sends it; so is a tool call with other arguments.
- **Tool arguments** arrive with the types that the tool's schema asks for. The model writes them freely, though: check them as you would with any model.

## Safety

- **Only this computer can connect,** unless you say otherwise. The server listens on 127.0.0.1 and ::1; [`--host`](#from-other-machines) changes that and works only together with a key.
- **Web pages cannot use it.** A browser says which page a request comes from, and only pages of this computer are let in, with `--host` also the server's own chat page. Requests that reach the server under a foreign name are refused as well, or with `--host` need the key like all others.
- **Every program of yours can use it:** keys are not checked, unless you start the server with `--api-key`. Then only the chat page's own files, which contain nothing secret, and `/health` can be had without the key.
- **Nothing is written down by the server.** The window shows one line per request with numbers of tokens and times, never a text or a picture.
- **The chat page can only talk to TriDrake,** and for [web search](#web-search) to Exa. The browser is told to load and send nothing elsewhere, whatever an answer contains, and answers are shown as text, never run as a page.
- **Nothing is fetched.** The server opens no connections of its own, not even for a picture that a request links to.

The computer does not go to sleep while the server runs.

## For developers

`src/serve` has one file per job: `openai` and `anthropic` turn requests into one common `Request` and events into each format, `pictures` unpacks what clients send as pictures, `prompt` makes the tokens, `answer` takes thinking, text and calls apart, `server` does HTTP and the queue, `page` hands out the chat page (`src/serve/page`, plain HTML, CSS and JavaScript that CMake puts into the program), `serve` runs the model. Clients' threads only read, count and send. The model works on the main thread alone.

**Tested so far:** Claude Code 2.1, Codex 0.167, OpenCode 2.6 and VS Code 1.151 each solved four small tasks with the server (a question about a project, a bug to find and fix, a new feature with its documentation, a chart to read from a PNG file), without a refused request. The official Python packages, `openai` 3.76.1 and `anthropic` 2.25.0: answers, streams, thinking, tools, the tool runner, prescribed JSON, several requests at once, errors. Web search: OpenCode and the chat page answered a question about an event that the model cannot know, with the right source, and said that they did not know it when the search was off. The chat page: questions, a picture, a text of 55,000 tokens, stopping, going back to an earlier chat. Chat programs with windows of their own have not been tried yet.

`scripts\test.ps1 -Unit` tests all of it except the model, over real connections. `scripts\test.ps1 -Server` talks to the real thing, `-Sdk` does it with the official packages ([TESTING.md](TESTING.md)).
