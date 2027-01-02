"""Starts the server with the real model and talks to it like a chat program and like a coding tool. Python's standard library is enough.
usage: check.py <tridrake.exe> cpu|npu|split|gpu|both|write|save|long|sdk <log file> [parts, such as openai_tools] [--package]      scripts/test.ps1 -Server sets the paths and guards the memory
save: as TriDrake starts without options, NPU and GPU read and the GPU writes, which takes the least power. both: the same, but the CPU writes
split: with --npu-cpu, the CPU computes the experts for the NPU, as on a computer with 32 GB
npu: without options and without the GPU library in the path, so that the NPU has to read alone. gpu, write: without the NPU, the CPU or the GPU writes
long: like save, with texts so long that layers change hands between GPU and NPU, see long_texts.py
sdk: the official packages on the CPU, see sdk.py. As from another machine: with a key, at an address that is not 127.0.0.1 (but reaches no further)
--package: this tridrake.exe stands in an unpacked package. Then the DLLs that it loads must come from there too, those for NPU and GPU included"""
import base64, http.client, json, os, re, signal, struct, subprocess, sys, time, zlib

EXE, SET, LOG, *PARTS = [a for a in sys.argv[1:] if a != '--package']
PACKAGE = '--package' in sys.argv
sys.stdout.reconfigure(encoding='utf-8')
PORT = 8497
HOST, KEY = ('127.0.0.2', 'only-for-this-test') if SET == 'sdk' else ('127.0.0.1', '')
HERE = os.path.dirname(os.path.abspath(__file__))
bad = 0


def check(what, good, detail=''):
    global bad
    bad += not good
    print(('ok     ' if good else 'FAILED ') + what + (f'   [{detail}]' if detail != '' else ''), flush=True)


def send(path, body=None, headers={}):
    c = http.client.HTTPConnection(HOST, PORT, timeout=300)
    c.request('POST' if body else 'GET', path, json.dumps(body) if body else None, {'Content-Type': 'application/json', **headers})
    return c, c.getresponse()


def ask(path, body):
    c, r = send(path, body)
    j = json.loads(r.read())
    c.close()
    return r.status, j


def stream(path, body):
    """the JSON of every event, and how long the first one with content took"""
    t = time.time()
    c, r = send(path, {**body, 'stream': True})
    events = []
    for line in r:
        if line.startswith(b'data: ') and line.strip() != b'data: [DONE]':
            events.append(json.loads(line[6:]))
    c.close()
    return events, time.time() - t


def chat(messages, **more):
    status, j = ask('/v1/chat/completions', {'messages': messages, 'temperature': 0, 'max_tokens': 400, 'reasoning_effort': 'none', **more})
    if status != 200:
        check('the server answers', False, j)
        return {'content': ''}, {'prompt_tokens': 0, 'completion_tokens': 0}, 0, ''
    return j['choices'][0]['message'], j['usage'], j['usage']['prompt_tokens_details']['cached_tokens'], j['choices'][0]['finish_reason']


READERS = {'npu': 'NPU', 'split': 'NPU and CPU', 'gpu': 'GPU', 'both': 'NPU and GPU', 'write': 'GPU', 'save': 'NPU and GPU', 'long': 'NPU and GPU'}


def user(text): return {'role': 'user', 'content': text}


WEATHER = {'name': 'get_weather', 'description': 'Current weather of a city',
           'parameters': {'type': 'object', 'required': ['city', 'days'], 'properties': {
               'city': {'type': 'string'}, 'days': {'type': 'integer', 'description': 'number of days to forecast'}}}}


def writer():
    """who has written the last answer: the GPU can take over between two questions, and it rounds differently from the CPU"""
    time.sleep(0.3)  # the server's line comes after the answer
    lines = [l for l in open(LOG, encoding='utf-8', errors='replace').read().splitlines() if re.search(r'; wrote \d+', l)]
    return 'GPU' if lines and ' on the GPU in ' in lines[-1].split('; wrote ')[-1] else 'CPU'


def conversation():
    """what is known stays known, and going back gives the same text as reading everything again"""
    first = [user('Name three rivers in Europe, one per line, nothing else.')]
    a, u, known, why = chat(first)
    check('a first answer', a['content'].count('\n') == 2 and why == 'stop', a['content'].replace('\n', ', '))
    second = first + [a, user('Which of them is the longest? One short sentence.')]
    b, v, known, _ = chat(second)
    check('the next message is read alone', known == u['prompt_tokens'] + u['completion_tokens'], f"{known} of {v['prompt_tokens']} known: {b['content']}")
    wrote = writer()
    again, v2, known, _ = chat(second)
    check('the same question again reads nothing', known == v['prompt_tokens'], f"{known} of {v['prompt_tokens']} known")
    if writer() != wrote: b, again = again, chat(second)[0]  # both from the same one
    check('and gets the same answer', again['content'] == b['content'], f'written by the {writer()}' + (f', before by the {wrote}' if writer() != wrote else ''))
    other, w, known, _ = chat(first + [a, user('Which of them flows through Vienna? Answer with the name.')])
    check('a changed message goes back only as far as it must', known >= u['prompt_tokens'], f"{known} of {w['prompt_tokens']} known: {other['content']}")
    chat([user('Say hello.')])  # another conversation: this one is too short to be kept
    fresh, w, known, _ = chat(first + [a, user('Which of them flows through Vienna? Answer with the name.')])
    check('reading it all again gives the same answer', fresh['content'] == other['content'] and known == 0, f'{known} known')


def openai():
    status, j = ask('/v1/models', None)
    check('the list of models', status == 200 and len(j['data']) == 1, j['data'][0]['id'])
    events, _ = stream('/v1/chat/completions', {'messages': [user('What is 17 * 23? Think briefly.')], 'reasoning_effort': 'low',
                                                'stream_options': {'include_usage': True}, 'max_completion_tokens': 2000})
    deltas = [e['choices'][0]['delta'] for e in events if e['choices']]
    thinking = ''.join(d.get('reasoning_content') or '' for d in deltas)
    text = ''.join(d.get('content') or '' for d in deltas)
    use = events[-1]['usage']
    check('a stream with thinking', thinking and '391' in text and len(deltas) > 5, f"{len(deltas)} pieces, {use['completion_tokens_details']['reasoning_tokens']} tokens of thinking: {text[-60:]!r}")
    a, _, _, why = chat([user('Count from 1 to 50, separated by spaces.')], max_tokens=10)
    check('the limit ends an answer', why == 'length', a['content'])
    a, _, _, why = chat([user('Count from 1 to 20, separated by spaces.')], stop=[' 7'])
    check('a stop text ends an answer', why == 'stop' and a['content'].endswith('6'), a['content'])


def openai_tools():
    talk, tools = [user('How is the weather in Zürich for the next 3 days? Use the tool.')], [{'type': 'function', 'function': WEATHER}]
    a, u, _, why = chat(talk, tools=tools, reasoning_effort='low', max_tokens=2000)
    calls = a.get('tool_calls') or []
    given = json.loads(calls[0]['function']['arguments']) if calls else {}
    check('OpenAI: a tool is called', why == 'tool_calls' and len(calls) == 1 and 'rich' in given.get('city', '') and given.get('days') == 3, given)
    if not calls: return
    a.pop('reasoning_content', None)  # most programs do not send it back
    talk += [a, {'role': 'tool', 'tool_call_id': calls[0]['id'], 'content': '{"day 1": "hail", "day 2": "sun, 31 degrees", "day 3": "fog"}'}]
    b, _, known, why = chat(talk, tools=tools, reasoning_effort='low', max_tokens=2000)
    check('OpenAI: its result is used', why == 'stop' and 'hail' in b['content'].lower() and '31' in b['content'], repr(b['content'][:80]))
    check('OpenAI: only the result is read', known == u['prompt_tokens'] + u['completion_tokens'], f'{known} known')
    a, _, _, why = chat([user('Hello!')], tools=tools, tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
    check('OpenAI: a tool that must be called', why == 'tool_calls' and a['tool_calls'][0]['function']['name'] == 'get_weather', a.get('tool_calls', [{}])[0].get('function'))


def anthropic():
    tool = {'name': WEATHER['name'], 'description': WEATHER['description'], 'input_schema': WEATHER['parameters']}
    body = {'model': 'any', 'max_tokens': 2000, 'temperature': 0, 'system': 'You are a weather assistant.', 'tools': [tool],
            'thinking': {'type': 'adaptive'}, 'output_config': {'effort': 'low'},
            'messages': [user('Compare the weather in Oslo and Rome tomorrow. Use the tool for both.')]}
    status, count = ask('/v1/messages/count_tokens', {k: v for k, v in body.items() if k not in ('max_tokens', 'temperature')})
    content, usage, why, order = [], {}, '', []
    events, _ = stream('/v1/messages', body)
    for e in events:
        order.append(e['type'])
        if e['type'] == 'content_block_start': content.append({**e['content_block'], 'json': ''})
        if e['type'] == 'content_block_delta':
            d, block = e['delta'], content[e['index']]
            key = {'text_delta': 'text', 'thinking_delta': 'thinking', 'signature_delta': 'signature', 'input_json_delta': 'json'}[d['type']]
            block[key] += d['partial_json' if key == 'json' else key]
        if e['type'] == 'message_delta': why, usage = e['delta']['stop_reason'], e['usage']
    for block in content:
        given = block.pop('json')
        if block['type'] == 'tool_use': block['input'] = json.loads(given)
    calls = [b for b in content if b['type'] == 'tool_use']
    check('Anthropic: events in order', order[0] == 'message_start' and order[-2:] == ['message_delta', 'message_stop'], f'{len(order)} events')
    check('Anthropic: tokens counted before', status == 200 and count['input_tokens'] == usage['input_tokens'] + usage['cache_read_input_tokens'], count)
    check('Anthropic: a tool is called', why == 'tool_use' and calls and calls[0]['name'] == 'get_weather', [c['input'] for c in calls])
    if not calls: return
    # one call after the other or both at once, as the model likes
    for _ in range(3):
        body['messages'] += [{'role': 'assistant', 'content': content}, {'role': 'user', 'content': [
            {'type': 'tool_result', 'tool_use_id': c['id'], 'content': [{'type': 'text', 'text': 'snow, -12 degrees' if 'Oslo' in c['input']['city'] else 'sun, 24 degrees'}]} for c in calls]}]
        before = usage
        status, j = ask('/v1/messages', body)
        content, usage = j['content'], j['usage']
        calls = [b for b in content if b['type'] == 'tool_use']
        if not calls: break
    text = ''.join(b['text'] for b in content if b['type'] == 'text')
    check('Anthropic: the results are used', j['stop_reason'] == 'end_turn' and '12' in text and '24' in text, repr(text[:80]))
    check('Anthropic: only the results are read', usage['cache_read_input_tokens'] == before['input_tokens'] + before['cache_read_input_tokens'] + before['output_tokens'], usage)


def leaving():
    c, r = send('/v1/chat/completions', {'messages': [user('Write a very long story about a lighthouse.')], 'stream': True, 'reasoning_effort': 'none'})
    for _ in range(20): r.readline()
    r.close()
    c.close()
    t = time.time()
    a, _, _, _ = chat([user('Say hello.')])
    check('the server stops when the client leaves', time.time() - t < 8, f'the next answer came after {time.time() - t:.1f} s')


def pages(start, end):
    """a long text that stays the same: an old version of DESIGN.md and docs/NPU.md. Other words can make the model answer differently"""
    return open(os.path.join(HERE, 'pages.txt'), encoding='utf-8').read()[start:end]


def leave_after(seconds, messages):
    c, r = send('/v1/chat/completions', {'messages': messages, 'stream': True, 'reasoning_effort': 'none', 'temperature': 0})
    time.sleep(seconds)
    r.close()
    c.close()


def leaving_the_reader():
    """clients that leave while the NPU or GPU reads: a new text, then a long message in the middle of a conversation"""
    talk = [user(pages(60000, 86000) + '\n\nThe secret code is 6117-copper.\n\nWhat is the secret code? Answer with the code only.')]
    leave_after(4, talk)
    a, u, known, _ = chat(talk)
    check('the reader goes on where a client left it', 1000 < known < u['prompt_tokens'] and '6117-copper' in a['content'], f"{known} of {u['prompt_tokens']} known: {a['content']!r}")
    talk += [a, user(pages(86000, 104000) + '\n\nThe second code is 2904-silver.\n\nName the secret code and the second code, nothing else.')]
    leave_after(1.5, talk)  # the NPU is ahead: with a fast model it is done with its share after 3
    b, v, known, _ = chat(talk)
    check('also in the middle of a conversation', u['prompt_tokens'] + u['completion_tokens'] + 1000 < known < v['prompt_tokens'] and '6117-copper' in b['content'] and '2904-silver' in b['content'],
          f"{known} of {v['prompt_tokens']} known: {b['content']!r}")


def several():
    """two long conversations by turns, with a small question and a client that leaves in between: nothing is read twice"""
    size = 7000 if SET == 'cpu' else 40000
    talks = {}
    for code, start in ('3390-violet', 10000), ('8145-bronze', 55000):
        talks[code] = [user(pages(start, start + size) + f'\n\nThe secret code is {code}.\n\nWhat is the secret code? Answer with the code only.')]
    read = {}

    def turn(code, question=None):
        if question: talks[code].append(user(question))
        t = time.time()
        a, u, known, _ = chat(talks[code])
        first, before = code not in read, read.get(code, 0)
        talks[code].append(a)
        read[code] = u['prompt_tokens'] + u['completion_tokens']
        check(f'conversation {code}, ' + ('new' if first else 'continued'), known == before and code in a['content'].lower().replace(' ', ''),
              f"{known} of {u['prompt_tokens']} known, {time.time() - t:.1f} s: {a['content']!r}")

    again = 'What was the secret code? Answer with the code only.'
    turn('3390-violet')
    chat([user('Say hello.')])
    turn('8145-bronze')
    turn('3390-violet', again)
    turn('8145-bronze', again)
    if SET != 'cpu': leave_after(3, [user(pages(30000, 90000) + '\n\nWhat is this about?')])
    chat([user('Write the numbers from 1 to 200, separated by spaces.')], max_tokens=600)
    turn('3390-violet', again)
    turn('8145-bronze', again)
    code = '3390-violet'  # another question in the place of the last one
    b, u, known, _ = chat(talks[code][:-2] + [user('Spell the secret code backwards.')])
    check('back to an earlier place in a conversation that had to wait', 1000 < known < read[code] and known > u['prompt_tokens'] - 100, f"{known} of {u['prompt_tokens']} known: {b['content']!r}")


def instructions():
    """a coding tool begins every session with the same long instructions: they are read once"""
    rules = {'role': 'system', 'content': pages(60000, 69000) + '\n\nThe house word is 2281-saffron. If you are asked for it, answer with the word only.'}
    tools = [{'type': 'function', 'function': {**WEATHER, 'description': WEATHER['description'] + '. ' + pages(80000, 87000), 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}}}}]
    t = time.time()
    a, u, known, _ = chat([rules, user('Say hello.')], tools=tools)
    first = time.time() - t
    check('the first session reads the instructions', known < 100, f"{known} of {u['prompt_tokens']} known, {first:.1f} s")
    for text in ('What is the house word?', 'Which of the two comes first in the alphabet, the letter K or the letter B? Then name the house word.'):
        t = time.time()
        b, u2, known, _ = chat([rules, user(text)], tools=tools)
        check('the next session knows them', u2['prompt_tokens'] - 60 < known < u2['prompt_tokens'] and '2281-saffron' in b['content'],
              f"{known} of {u2['prompt_tokens']} known, {time.time() - t:.1f} s: {b['content']!r}")
    for number, word in enumerate(('5104-indigo', '7730-ochre')):  # the first of them shows that there is something to share
        other = {'role': 'system', 'content': f'The house word is {word}. If you are asked for it, answer with the word only.'}
        b, u2, known, _ = chat([other, user('What is the house word?')], tools=tools)
        check('other instructions, the same tools' + (', once more' if number else ''), (1000 < known < u2['prompt_tokens'] if number else known < 100) and word in b['content'],
              f"{known} of {u2['prompt_tokens']} known: {b['content']!r}")
    c, u3, known, _ = chat([rules, user('Say hello.'), a, user('What is the house word?')], tools=tools)
    # it was too short to be kept itself, but its instructions are there
    check('and the first session goes on', known > u['prompt_tokens'] - 60 and '2281-saffron' in c['content'], f"{known} of {u3['prompt_tokens']} known: {c['content']!r}")


def json_format():
    """answers in a prescribed form, in all three APIs"""
    city = {'type': 'object', 'additionalProperties': False, 'required': ['name', 'population', 'rivers', 'size', 'mayor'], 'properties': {
        'name': {'type': 'string'}, 'population': {'type': 'integer'}, 'rivers': {'type': 'array', 'items': {'type': 'string'}, 'maxItems': 3},
        'size': {'enum': ['tiny', 'gigantic']}, 'mayor': {'anyOf': [{'type': 'string', 'maxLength': 40}, {'type': 'null'}]}}}

    def fits(s):
        j = json.loads(s)
        return list(j) == list(city['properties']) and type(j['population']) is int and j['size'] in ('tiny', 'gigantic') and len(j['rivers']) <= 3
    ask_for = 'Describe Vienna in one short sentence of plain prose, no JSON.'  # what the format says must win
    for effort in ('none', 'low'):
        t = time.time()
        a, u, _, why = chat([user(ask_for)], response_format={'type': 'json_schema', 'json_schema': {'name': 'city', 'strict': True, 'schema': city}}, reasoning_effort=effort, max_tokens=3000)
        check(f'chat completions, thinking {effort}', why == 'stop' and fits(a['content']), f"{a['content']!r}, {u['completion_tokens']} tokens in {time.time() - t:.1f} s")
    a, _, _, why = chat([user('Name three colours as JSON.')], response_format={'type': 'json_object'})
    check('any JSON object', why == 'stop' and isinstance(json.loads(a['content']), dict), a['content'])
    status, j = ask('/v1/responses', {'input': ask_for, 'reasoning': {'effort': 'low'}, 'text': {'format': {'type': 'json_schema', 'name': 'city', 'schema': city}}})
    check('responses', status == 200 and j['output'][-1]['type'] == 'message' and fits(j['output'][-1]['content'][0]['text']), j['output'][-1])
    status, j = ask('/v1/messages', {'max_tokens': 2000, 'thinking': {'type': 'disabled'}, 'messages': [user(ask_for)], 'output_config': {'format': {'type': 'json_schema', 'schema': city}}})
    check('messages', status == 200 and fits(j['content'][0]['text']), j['content'])
    tools = [{'type': 'function', 'function': {**WEATHER, 'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}}]
    a, _, _, why = chat([user('Call the tool get_weather for Vienna now. You do not know the weather, so do not answer before you have its result.')], tools=tools, response_format={'type': 'json_schema', 'json_schema': {'name': 'city', 'schema': city}})
    check('a tool can still be used', why == 'tool_calls' and a['tool_calls'][0]['function']['name'] == 'get_weather', a)


def png(wide, high, color):
    """a picture file. color(x, y) gives red, green and blue"""
    rows = b''.join(b'\0' + bytes(v for x in range(wide) for v in color(x, y)) for y in range(high))
    part = lambda name, data: struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))
    return b'\x89PNG\r\n\x1a\n' + part(b'IHDR', struct.pack('>IIBBBBB', wide, high, 8, 2, 0, 0, 0)) + part(b'IDAT', zlib.compress(rows)) + part(b'IEND', b'')


def pictures():
    """in all three APIs, in tool results, next to each other, and in a second message without encoding them again"""
    if not os.environ.get('TRIDRAKE_MMPROJ'): return check('pictures: left out, because tridrake.local.json names no picture encoder', True)
    red, green, blue, yellow, white = (220, 20, 20), (20, 160, 40), (30, 60, 220), (250, 220, 0), (255, 255, 255)
    flag = png(480, 320, lambda x, y: red if x < 240 else blue)
    circle = png(320, 320, lambda x, y: green if (x - 160) ** 2 + (y - 160) ** 2 < 100 ** 2 else white)
    url = lambda file: 'data:image/png;base64,' + base64.b64encode(file).decode()
    words = lambda text: set(re.findall('[a-z]+', text.lower()))
    show = lambda text, *files: {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': url(f)}} for f in files] + [{'type': 'text', 'text': text}]}

    first = [show('Which color is the left half, and which the right half? Answer like this: left=..., right=...', flag)]
    a, u, known, _ = chat(first)
    left, right = (re.search(side + r'\W+(\w+)', a['content'].lower()) for side in ('left', 'right'))
    check('a picture is seen', left and right and left[1] == 'red' and right[1] == 'blue', a['content'])
    check('it has the right number of tokens', 150 <= u['prompt_tokens'] <= 220, u['prompt_tokens'])  # 15 x 10 pieces
    b, v, known, _ = chat(first + [a, user('Name a country whose flag has only these two colors or these two and white. One word.')])
    check('the next message does not read the picture again', known == u['prompt_tokens'] + u['completion_tokens'], f"{known} of {v['prompt_tokens']} known: {b['content']}")
    c, w, known, _ = chat([show('Which color is the left half, and which the right half? Answer like this: left=..., right=...', png(480, 320, lambda x, y: yellow if x < 240 else green))])
    check('another picture of the same size is another picture', {'yellow', 'green'} <= words(c['content']) and known < 40, f"{known} known: {c['content']}")
    d, _, _, _ = chat([show('What shape and color do you see in the first picture, and which two colors in the second?', circle, flag)])
    check('two pictures in one message', {'green', 'circle', 'red', 'blue'} <= words(d['content']), d['content'][:200])

    status, j = ask('/v1/responses', {'model': 'any', 'temperature': 0, 'reasoning': {'effort': 'none'}, 'max_output_tokens': 200,
                                      'input': [{'role': 'user', 'content': [{'type': 'input_text', 'text': 'Which shape is this, and which color has it?'}, {'type': 'input_image', 'image_url': url(circle), 'detail': 'low'}]}]})
    text = ''.join(p['text'] for o in j.get('output', []) if o['type'] == 'message' for p in o['content'])
    check('pictures in /v1/responses', status == 200 and {'green', 'circle'} <= words(text), text[:200] or j)

    picture = {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': base64.b64encode(circle).decode()}}
    tool = {'name': 'take_screenshot', 'description': 'Takes a picture of the screen', 'input_schema': {'type': 'object', 'properties': {}}}
    status, j = ask('/v1/messages', {'model': 'any', 'max_tokens': 300, 'temperature': 0, 'tools': [tool], 'thinking': {'type': 'disabled'}, 'messages': [
        user('Take a screenshot and tell me the shape and the color you see.'), {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 'toolu_1', 'name': 'take_screenshot', 'input': {}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'toolu_1', 'content': [picture]}]}]})
    text = ''.join(p.get('text', '') for p in j.get('content', []))
    check('a tool returns a picture', status == 200 and {'green', 'circle'} <= words(text), text[:200] or j)

    for what, part in (('a link', 'https://example.com/a.png'), ('a damaged file', url(flag[:60])), ('no picture', 'data:image/png;base64,aGVsbG8=')):
        status, j = ask('/v1/chat/completions', {'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': part}}]}]})
        check('refused: ' + what, status == 400, j.get('error', {}).get('message'))


def large_picture():
    """a picture as large as a screen, once NPU or GPU can help; the CPU alone would need 20 seconds to encode it"""
    if not os.environ.get('TRIDRAKE_MMPROJ'): return
    colors = {'red': (220, 20, 20), 'green': (20, 160, 40), 'blue': (30, 60, 220), 'yellow': (250, 220, 0), 'black': (0, 0, 0), 'white': (255, 255, 255)}
    orders = [('red', 'green', 'blue', 'yellow'), ('yellow', 'black', 'red', 'white'), ('white', 'blue', 'green', 'red'), ('blue', 'yellow', 'white', 'black'), ('green', 'red', 'black', 'blue'), ('black', 'white', 'yellow', 'green')]
    said = lambda: open(LOG, encoding='utf-8', errors='replace').read()
    end = time.time() + 120
    while f'the CPU reads until the {READERS[SET]} can' in said() and ' on the ' + READERS[SET] + ', in ' not in said() and time.time() < end:
        chat([user('The number is %d. ' % time.time() + pages(0, 9000) + 'Say OK.')], max_tokens=3)  # until the CPU no longer has to read
    before = said()
    for order in orders[:2]:
        p = [colors[c] for c in order]
        file = png(1920, 1080, lambda x, y: p[(x >= 960) + 2 * (y >= 540)])
        t = time.time()
        talk = [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(file).decode()}},
                                             {'type': 'text', 'text': 'Four fields: name the color of the top left, top right, bottom left, bottom right one, in this order, four words only.'}]}]
        t = time.time()
        a, u, _, _ = chat(talk)
        check('a picture as large as the screen', tuple(re.findall('[a-z]+', a['content'].lower())) == order and 1900 < u['prompt_tokens'] < 2200, f"{a['content']!r}, {u['prompt_tokens']} tokens, {time.time() - t:.1f} s")
        t = time.time()
        b, _, known, _ = chat(talk + [a, user('Which color is at the bottom right? One word.')])
        check('a second question about it', order[3] in b['content'].lower() and known == u['prompt_tokens'] + u['completion_tokens'], f"{b['content']!r}, {known} known, {time.time() - t:.1f} s")
    where = 'NPU' if SET in ('npu', 'split') else 'GPU'
    check('encoded on the ' + where, said()[len(before):].count('1 picture encoded on the ' + where) == 2)


def long_text():
    text = pages(0, 52000)
    text = text[:20000] + '\n\nThe secret code of this document is 7413-cobalt.\n\n' + text[20000:]
    body = {'messages': [user(text + '\n\nWhat is the secret code of this document? Answer with the code only.')], 'reasoning_effort': 'none', 'temperature': 0}
    leave_after(6, body['messages'])
    t = time.time()
    a, u, known, _ = chat(**body)
    check('a long text, read after a first try was stopped', '7413-cobalt' in a['content'], f"{a['content']!r}, {known} of {u['prompt_tokens']} known, {time.time() - t:.1f} s")
    check('what the first try had read is not lost', known > 0, f'{known} known')
    talk = body['messages'] + [a, user('Spell the code backwards.')]
    t = time.time()
    b, u2, known, _ = chat(talk)
    check('the conversation goes on', known == u['prompt_tokens'] + u['completion_tokens'], f'{known} known, {time.time() - t:.1f} s: {b["content"]!r}')
    for code in ('5520-amber', '9034-violet'):  # each one takes the place of the last message
        new = user(text[30000:33500] + f'\n\nThe second code is {code}.\n\nName the secret code of the first text and the second code, nothing else.')
        t = time.time()
        b, _, known, _ = chat(body['messages'] + [a, new])
        check('another long message instead of the last one', known >= u['prompt_tokens'] and code in b['content'] and '7413-cobalt' in b['content'],
              f'{known} known, {time.time() - t:.1f} s: {b["content"]!r}')
    t = time.time()
    b2, _, known, _ = chat(body['messages'])
    check('back to the first answer', b2['content'] == a['content'] and known == u['prompt_tokens'], f'{known} known, {time.time() - t:.1f} s')
    status, j = ask('/v1/messages', {'max_tokens': 5, 'messages': [user(text * 12)]})
    check('a text that is too long is refused', status == 400 and j['error']['message'].startswith('prompt is too long: '), j['error']['message'])


def libraries(wait):
    """what the running server has really loaded, and whether it comes from the package. wait: seconds that NPU and GPU have to begin"""
    need = ['ggml-opencl.dll'] * (SET in ('gpu', 'both', 'write', 'save', 'long')) + ['ggml-hexagon.dll'] * (SET in ('npu', 'split', 'both', 'save', 'long'))
    shell = os.path.join(os.environ['SystemRoot'], 'System32', 'WindowsPowerShell', 'v1.0', 'powershell.exe')
    env = {k: v for k, v in os.environ.items() if k.upper() != 'PSMODULEPATH'}  # that of PowerShell 7 would confuse it
    r = subprocess.run([shell, '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', os.path.join(HERE, '..', 'package', 'loaded.ps1'), '-Id', str(server.pid), '-Package', os.path.dirname(EXE),
                        '-WaitSec', str(wait)] + (['-Need', ','.join(need)] if need else []), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    if r.returncode or not wait: print(r.stdout.decode('utf-8', 'replace').replace('\r', ''), end='')
    check('the DLLs come from the package' + (', and those for ' + READERS[SET] + ' are there' if need else ''), r.returncode == 0)
    return r.returncode == 0


OUT = os.path.join(HERE, '..', '..', 'out')
sys.pycache_prefix = os.path.join(OUT, 'pycache')
if SET == 'sdk':
    sys.path += [HERE, os.path.join(OUT, 'sdk')]
    import sdk
    sdk.ROOT, sdk.KEY, sdk.check = f'http://{HOST}:{PORT}', KEY, check
if SET == 'long':
    sys.path.insert(0, HERE)
    import long_texts
    flag = png(480, 320, lambda x, y: (220, 20, 20) if x < 240 else (30, 60, 220))
    long_texts.show = lambda text: {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,' + base64.b64encode(flag).decode()}}, {'type': 'text', 'text': text}]}
    long_texts.said = lambda: open(LOG, encoding='utf-8', errors='replace').read()
    long_texts.chat, long_texts.check, long_texts.leave_after, long_texts.pages, long_texts.user = chat, check, leave_after, pages, user
def usual_limit():
    """GiB that Windows lets NPU and GPU use by its own rule. With more (scripts/graphics-memory.ps1) the NPU has all its layers from the start, and none change hands."""
    import ctypes
    status = (ctypes.c_uint64 * 8)(); ctypes.cast(status, ctypes.POINTER(ctypes.c_uint32))[0] = 64
    assert ctypes.windll.kernel32.GlobalMemoryStatusEx(status)
    ram = status[1] / 2**30
    return f'{min(ram * 0.8, max(ram - 16, ram / 2)):.2f}'
with open(LOG, 'wb') as log:
    args = [EXE, '--serve', '--port', str(PORT)] + (['--host', HOST, '--api-key', KEY] if KEY else []) + ([] if SET == 'npu' else ['--npu-cpu'] if SET == 'split' else ['--mode', 'long-context'] if SET == 'both' else ['--gpu', '--mode', 'long-context'] if SET == 'gpu' else ['--gpu', '--mode', 'quiet'] if SET == 'write' else [] if SET in ('save', 'long') else ['--cpu', '--ctx', '32768'])
    more = {'TRIDRAKE_ROWS': '4096', 'TRIDRAKE_TRACE': '1'} if SET == 'save' else {'TRIDRAKE_TRACE': '1', 'TRIDRAKE_TEST_LIMIT': usual_limit()} if SET == 'long' else {}  # the cache begins that small and has to grow on the way
    server = subprocess.Popen(args, env={**os.environ, **more}, stdout=log, stderr=log, stdin=subprocess.DEVNULL, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        t = time.time()
        while server.poll() is None:
            try:
                if ask('/health', None)[0] == 200: break
            except OSError: time.sleep(0.5)
        check('the server starts', server.poll() is None, f'{time.time() - t:.0f} s')
        if SET in READERS:
            said = open(LOG, encoding='utf-8', errors='replace').read()
            check('it reads on the ' + READERS[SET], f'the CPU reads until the {READERS[SET]} can\n' in said and ('trying the NPU alone' in said or 'the NPU alone reads faster' in said) == (SET == 'npu'))  # without our GPU library, or by choice
        if server.poll() is None and (not PACKAGE or libraries(120)):  # with other DLLs the answers would say nothing about the package
            parts = sdk.PARTS if SET == 'sdk' else long_texts.PARTS if SET == 'long' else [conversation, leaving, several, instructions, json_format, pictures] if SET == 'cpu' else [conversation, openai, openai_tools, json_format, pictures, anthropic, leaving, long_text, large_picture, instructions, leaving_the_reader, several]
            for part in [p for p in parts if not PARTS or p.__name__ in PARTS]:
                try:
                    part()
                except Exception as e:
                    check(part.__name__, False, repr(e))
            if PACKAGE and SET != 'long': libraries(0)  # once more: now it has loaded everything it needs. The last part of `long` wants the end at once
    finally:
        if server.poll() is None: server.send_signal(signal.CTRL_BREAK_EVENT)
        try:
            check('the server ends when asked to', server.wait(120) == 0, server.returncode)
        except subprocess.TimeoutExpired:
            check('the server ends when asked to', False, 'still running after 2 minutes')
            server.wait()
said = open(LOG, encoding='utf-8', errors='replace').read()
if SET in ('write', 'save'): check('the GPU has written', said.count(' on the GPU in ') > 10 and 'goes on' not in said, f"{said.count(' on the GPU in ')} answers")
if SET == 'long': long_texts.afterwards(said)
if SET == 'save': check('the cache has grown', '  cache for ' in said and 'graphics memory' not in said, re.findall('cache for .*', said))
print(said)
print(f'{bad} failed')
sys.exit(1 if bad else 0)
