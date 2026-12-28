"""The official packages of OpenAI and Anthropic against our server. check.py starts the server and calls the parts:
    check.py <tridrake.exe> sdk <log file> [parts]      scripts/test.ps1 -Sdk; docs/TESTING.md says how to get the packages"""
import asyncio, time

import anthropic, openai
from anthropic import beta_tool
from pydantic import BaseModel

MODEL = 'qwen4-35b-a3b'
ROOT, KEY, check = '', '', None  # set by check.py
KNOWN = {}  # what the tool below gives back


def gpt(kind=openai.OpenAI, key=None): return kind(base_url=ROOT + '/v1', api_key=key or KEY, timeout=120, max_retries=0)
def claude(kind=anthropic.Anthropic, key=None): return kind(base_url=ROOT, api_key=key or KEY, timeout=120, max_retries=0)


def error(call):
    """the exception a call ends with"""
    try:
        call()
    except Exception as e:
        return e


class GetStock(BaseModel):
    """How many pieces of an article are in the warehouse"""
    article: str
    warehouse: int


class City(BaseModel):
    name: str
    country: str


def wrong_key():
    e = error(lambda: gpt(key='none').models.list())
    check('openai: a wrong key', isinstance(e, openai.AuthenticationError) and e.code == 'invalid_api_key', repr(e))
    e = error(lambda: claude(key='none').messages.create(model=MODEL, max_tokens=5, messages=[{'role': 'user', 'content': 'Hi'}]))
    check('anthropic: a wrong key', isinstance(e, anthropic.AuthenticationError), repr(e))


def openai_basics():
    c = gpt()
    models = c.models.list().data
    check('openai: models', [m.id for m in models] == [MODEL] and c.models.retrieve(MODEL).id == MODEL)
    check('openai: an unknown model', isinstance(error(lambda: c.models.retrieve('gpt')), openai.NotFoundError))
    a = c.chat.completions.create(model=MODEL, messages=[{'role': 'developer', 'content': 'Answer with one word.'}, {'role': 'user', 'content': 'The capital of Italy?'}],
                                  reasoning_effort='none', temperature=0, max_completion_tokens=50)
    check('openai: an answer', 'Rome' in a.choices[0].message.content and a.choices[0].finish_reason == 'stop' and a.usage.total_tokens == a.usage.prompt_tokens + a.usage.completion_tokens,
          repr(a.choices[0].message.content))
    text, thinking, usage = '', '', None
    for chunk in c.chat.completions.create(model=MODEL, messages=[{'role': 'user', 'content': 'What is 13 * 17?'}], reasoning_effort='low', stream=True, stream_options={'include_usage': True}):
        for choice in chunk.choices:
            text += choice.delta.content or ''
            thinking += getattr(choice.delta, 'reasoning_content', None) or ''
        usage = chunk.usage or usage
    check('openai: a stream with thinking', '221' in text and thinking and usage.completion_tokens_details.reasoning_tokens > 0, repr(text[-40:]))


def openai_tools():
    """the streaming helper, a tool made from a class, and the message object sent back as it came"""
    c = gpt()
    tools = [openai.pydantic_function_tool(GetStock, name='get_stock')]
    talk = [{'role': 'user', 'content': 'How many of article "K-77" are in warehouse 4? Use the tool.'}]
    kinds = set()
    with c.chat.completions.stream(model=MODEL, messages=talk, tools=tools, reasoning_effort='low', temperature=0) as s:
        for event in s: kinds.add(event.type)
        a = s.get_final_completion().choices[0]
    calls = a.message.tool_calls or []
    given = calls[0].function.parsed_arguments if calls else None
    check('openai: a tool call from a stream', a.finish_reason == 'tool_calls' and given == GetStock(article='K-77', warehouse=4) and 'tool_calls.function.arguments.done' in kinds, repr(given))
    if not calls: return
    talk += [a.message, {'role': 'tool', 'tool_call_id': calls[0].id, 'content': '{"pieces": 381}'}]
    b = c.chat.completions.create(model=MODEL, messages=talk, tools=tools, reasoning_effort='low', temperature=0)
    check('openai: its result is used', '381' in (b.choices[0].message.content or ''), repr(b.choices[0].message.content))
    check('openai: only the result is read', b.usage.prompt_tokens_details.cached_tokens > 150, f'{b.usage.prompt_tokens_details.cached_tokens} of {b.usage.prompt_tokens} known')


def openai_responses():
    """the newer API: its streaming helper checks every event, and items go back as they came"""
    c = gpt()
    a = c.responses.create(model=MODEL, instructions='Answer with one word.', input='The capital of Italy?', reasoning={'effort': 'none'}, max_output_tokens=50)
    check('responses: an answer', 'Rome' in a.output_text and a.status == 'completed' and a.usage.total_tokens == a.usage.input_tokens + a.usage.output_tokens, repr(a.output_text))
    a = c.responses.create(model=MODEL, input='Count from 1 to 100.', reasoning={'effort': 'none'}, max_output_tokens=10)
    check('responses: cut off', a.status == 'incomplete' and a.incomplete_details.reason == 'max_output_tokens')
    tool = {**openai.pydantic_function_tool(GetStock, name='get_stock')['function'], 'type': 'function'}
    talk = [{'role': 'user', 'content': 'How many of article "K-77" are in warehouse 13 * 17 - 217? Use the tool.'}]
    for summary in ({'summary': 'auto'}, {}):
        kinds, last = [], None
        with c.responses.stream(model=MODEL, temperature=0, input=talk, tools=[tool], reasoning={'effort': 'high', **summary}, store=False) as s:
            for e in s: kinds.append(e.type)
            last = s.get_final_response()
        call = next(x for x in last.output if x.type == 'function_call')
        check(f'responses: a stream with thinking and a call, {summary or "no summary"}', GetStock.model_validate_json(call.arguments) == GetStock(article='K-77', warehouse=4)
              and ('response.reasoning_summary_text.delta' if summary else 'response.reasoning_text.delta') in kinds and kinds[0] == 'response.created' and kinds[-1] == 'response.completed', f'{call.arguments} {sorted(set(kinds))}')
    talk += [x.model_dump(exclude_none=True) for x in last.output] + [{'type': 'function_call_output', 'call_id': call.call_id, 'output': '318 pieces'}]
    a = c.responses.create(model=MODEL, temperature=0, input=talk, tools=[tool], reasoning={'effort': 'high'}, store=False)  # another effort would mean another beginning
    check('responses: the conversation goes on, and only the result is read', '318' in a.output_text and a.usage.input_tokens_details.cached_tokens >= last.usage.total_tokens - 2,
          f"{a.output_text or a.output!r}, {a.usage.input_tokens_details.cached_tokens} of {a.usage.input_tokens} known, {last.usage.total_tokens} before")
    a = c.responses.parse(model=MODEL, input='The capital of Italy, and its country?', text_format=City, temperature=0, reasoning={'effort': 'none'})
    check('responses: an answer as a class', a.output_parsed == City(name='Rome', country='Italy'), a.output_parsed)
    b = c.chat.completions.parse(model=MODEL, messages=[{'role': 'user', 'content': 'The capital of Italy, and its country?'}], response_format=City, reasoning_effort='none')
    check('openai: an answer as a class', b.choices[0].message.parsed == City(name='Rome', country='Italy'), b.choices[0].message.parsed)
    check('responses: an earlier answer is refused', isinstance(error(lambda: c.responses.create(model=MODEL, input='And?', previous_response_id='resp_1')), openai.BadRequestError))


def openai_refusals():
    c = gpt()
    hello = [{'role': 'user', 'content': 'Hello'}]
    for what, call in {
        'the old functions': lambda: c.chat.completions.create(model=MODEL, messages=hello, functions=[{'name': 'f', 'parameters': {'type': 'object', 'properties': {}}}], max_tokens=5),
        "OpenAI's own web search": lambda: c.chat.completions.create(model=MODEL, messages=hello, web_search_options={}, max_tokens=5),
        'a spoken answer': lambda: c.chat.completions.create(model=MODEL, messages=hello, modalities=['text', 'audio'], audio={'voice': 'alloy', 'format': 'wav'}, max_tokens=5),
    }.items():
        e = error(call)
        check(f'openai: {what} is refused', isinstance(e, openai.BadRequestError), getattr(e, 'body', None) and e.body.get('message') or repr(e))
    e = error(lambda: c.chat.completions.create(model=MODEL, messages=[{'role': 'user', 'content': 'word ' * 40000}]))
    check('openai: a text that is too long', isinstance(e, openai.BadRequestError) and e.code == 'context_length_exceeded', e)


def openai_async():
    """two questions at once, and a stream that is left in the middle"""
    async def both():
        async with gpt(openai.AsyncOpenAI) as c:
            ask = lambda q: c.chat.completions.create(model=MODEL, messages=[{'role': 'user', 'content': q + ' One word.'}], reasoning_effort='none', temperature=0)
            a, b = await asyncio.gather(ask('The capital of Spain?'), ask('The capital of Norway?'))
            check('openai: two at once', 'Madrid' in a.choices[0].message.content and 'Oslo' in b.choices[0].message.content)
            s = await c.chat.completions.create(model=MODEL, messages=[{'role': 'user', 'content': 'Write a very long story.'}], reasoning_effort='none', stream=True)
            async for chunk in s:
                if chunk.choices and chunk.choices[0].delta.content: break
            await s.close()
            t = time.time()
            await ask('The capital of Spain?')
            check('openai: a stream that is left ends', time.time() - t < 8, f'{time.time() - t:.1f} s')
    asyncio.run(both())


@beta_tool
def get_stock(article: str, warehouse: int) -> str:
    """How many pieces of an article are in the warehouse.

    Args:
        article: The article's number, such as K-77.
        warehouse: The number of the warehouse.
    """
    KNOWN['asked'] = KNOWN.get('asked', []) + [(article, warehouse)]
    return f'{100 * warehouse + 7} pieces'


def anthropic_basics():
    c = claude()
    models = c.models.list().data
    check('anthropic: models', [m.id for m in models] == [MODEL] and c.models.retrieve(MODEL).max_input_tokens == 32768)
    check('anthropic: an unknown model', isinstance(error(lambda: c.models.retrieve('claude')), anthropic.NotFoundError))
    a = c.messages.create(model=MODEL, max_tokens=50, thinking={'type': 'disabled'}, system='Answer with one word.', messages=[{'role': 'user', 'content': 'The capital of Italy?'}])
    check('anthropic: an answer', [b.type for b in a.content] == ['text'] and 'Rome' in a.content[0].text and a.stop_reason == 'end_turn', repr(a.content[0].text))
    more = dict(model=MODEL, thinking={'type': 'adaptive'}, output_config={'effort': 'low'}, messages=[{'role': 'user', 'content': 'What is 13 * 17?'}])
    kinds = []
    with c.messages.stream(max_tokens=2000, **more) as s:
        for event in s: kinds.append(event.type)
        a = s.get_final_message()
    check('anthropic: a stream with thinking', [b.type for b in a.content] == ['thinking', 'text'] and '221' in a.content[1].text and a.content[0].thinking and {'thinking', 'text', 'content_block_stop', 'message_stop'} <= set(kinds),
          repr(a.content[-1].text[-40:]))
    n = c.messages.count_tokens(**more).input_tokens
    check('anthropic: tokens counted before', n == a.usage.input_tokens + a.usage.cache_read_input_tokens, n)
    with c.messages.stream(max_tokens=300, model=MODEL, thinking={'type': 'disabled'}, stop_sequences=[' 7'], messages=[{'role': 'user', 'content': 'Count from 1 to 20, separated by spaces.'}]) as s:
        text = ''.join(s.text_stream)
        a = s.get_final_message()
    check('anthropic: a stop text', a.stop_reason == 'stop_sequence' and a.stop_sequence == ' 7' and text.endswith('6'), repr(text))


def anthropic_tools():
    """the runner that calls the tools itself, with and without streaming. It must not lose what was said before the call."""
    c = claude()
    for stream in (False, True):
        KNOWN.clear()
        runner = c.beta.messages.tool_runner(model=MODEL, max_tokens=2000, extra_body={'temperature': 0}, tools=[get_stock], stream=stream, output_config={'effort': 'low'}, thinking={'type': 'adaptive'},
                                             system='End every answer to the user with the word "Ahoy".',
                                             messages=[{'role': 'user', 'content': 'My name is Marmaduke. How many of article K-77 are in warehouse 4? Use the tool, then greet me by name and tell me.'}])
        a = runner.until_done()
        text = ''.join(b.text for b in a.content if b.type == 'text')
        check('anthropic: the tool runner' + (' with streaming' if stream else ''),
              KNOWN.get('asked') == [('K-77', 4)] and '407' in text and 'Marmaduke' in text and 'Ahoy' in text, f"{KNOWN.get('asked')} {text!r}")
        check('anthropic: only the result is read', a.usage.cache_read_input_tokens > 200, f'{a.usage.cache_read_input_tokens} known, {a.usage.input_tokens} read')


def anthropic_refusals():
    c = claude()
    hello = [{'role': 'user', 'content': 'Hello'}]
    thread = c.beta.messages.thread(model=MODEL, max_tokens=5)
    e = error(lambda: thread.send(hello[0]))
    check('anthropic: a conversation kept by the server is refused', isinstance(e, anthropic.BadRequestError) and e.body['error'].get('details', {}).get('error_code') == 'thread_unsupported_request', e)
    thread = c.beta.messages.thread(model=MODEL, max_tokens=50, thinking={'type': 'disabled'}, unsupported_request_behavior='continue_unthreaded')
    thread.send({'role': 'user', 'content': 'My cat is called Zebulon. Say hello to it.'})
    a = thread.send({'role': 'user', 'content': 'What is the name of my cat? One word.'})
    check('anthropic: and goes on without it if the program wants', 'Zebulon' in a.content[0].text, repr(a.content[0].text))
    a = c.messages.parse(model=MODEL, max_tokens=100, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': 'The capital of Italy, and its country?'}], output_format=City)
    check('anthropic: an answer as a class', a.parsed_output == City(name='Rome', country='Italy'), a.parsed_output)
    for what, call in {
        "Anthropic's own web search": lambda: c.messages.create(model=MODEL, max_tokens=5, messages=hello, tools=[{'type': 'web_search_20260318', 'name': 'web_search'}]),
        'an MCP server': lambda: c.beta.messages.create(model=MODEL, max_tokens=5, messages=hello, mcp_servers=[{'type': 'url', 'name': 'x', 'url': 'https://example.com/mcp'}]),
        'a summary instead of an answer': lambda: c.beta.messages.create(model=MODEL, max_tokens=5, messages=hello, compaction={'type': 'summarize'}),
    }.items():
        e = error(call)
        check(f'anthropic: {what} is refused', isinstance(e, anthropic.BadRequestError), getattr(e, 'body', None) and e.body['error']['message'] or repr(e))
    e = error(lambda: c.messages.create(model=MODEL, max_tokens=5, messages=[{'role': 'user', 'content': 'word ' * 40000}]))
    check('anthropic: a text that is too long', isinstance(e, anthropic.BadRequestError) and 'prompt is too long' in e.body['error']['message'], e.body['error']['message'])
    e = error(lambda: c.messages.batches.list())
    check('anthropic: batches do not exist', isinstance(e, anthropic.NotFoundError), e)


def anthropic_async():
    async def both():
        async with claude(anthropic.AsyncAnthropic) as c:
            ask = lambda q: c.messages.create(model=MODEL, max_tokens=50, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': q + ' One word.'}])
            a, b = await asyncio.gather(ask('The capital of Spain?'), ask('The capital of Norway?'))
            check('anthropic: two at once', 'Madrid' in a.content[0].text and 'Oslo' in b.content[0].text)
            async with c.messages.stream(model=MODEL, max_tokens=5000, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': 'Write a very long story.'}]) as s:
                async for _ in s.text_stream: break
            t = time.time()
            await ask('The capital of Spain?')
            check('anthropic: a stream that is left ends', time.time() - t < 8, f'{time.time() - t:.1f} s')
    asyncio.run(both())


PARTS = [wrong_key, openai_basics, openai_tools, openai_responses, openai_refusals, openai_async, anthropic_basics, anthropic_tools, anthropic_refusals, anthropic_async]
