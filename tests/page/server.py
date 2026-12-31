"""The chat page without the model: prepared answers, sent like the real server sends them. Python's standard library is enough.
server.py [port]        for looking at the page while working on it; it reads the files of src/serve/page again with every request
server.py --test        runs tests/page/test.js in Edge, without a window and with a profile of its own, and says what failed: once at 127.0.0.1, and once
                        at a name that Edge takes for another machine, where browsers allow less and this server asks for a key"""
import http.server, json, os, re, shutil, subprocess, sys, tempfile, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.dont_write_bytecode = True
sys.path.insert(0, HERE)
import documents
PAGE = os.path.join(HERE, '..', '..', 'src', 'serve', 'page')
FILES = {'/': (PAGE, 'index.html'), '/page.css': (PAGE, 'page.css'), '/page.js': (PAGE, 'page.js'), '/markdown.js': (PAGE, 'markdown.js'), '/documents.js': (PAGE, 'documents.js'), '/dragons.svg': (PAGE, 'dragons.svg'),
         '/test': (HERE, 'test.html'), '/test.js': (HERE, 'test.js')}
PDFJS = os.path.join(HERE, '..', '..', 'data', 'pdfjs')  # from scripts/get-pdfjs.ps1
if not os.path.exists(PDFJS): sys.exit('data/pdfjs is missing: run scripts/get-pdfjs.ps1')
for folder in (os.path.join(PDFJS, 'legacy', 'build'), os.path.join(PDFJS, 'cmaps')):
    for f in os.listdir(folder): FILES['/pdfjs/' + f] = (folder, f)
TYPES = {'mjs': 'text/javascript', 'bcmap': 'application/octet-stream', 'html': 'text/html', 'css': 'text/css', 'js': 'text/javascript', 'svg': 'image/svg+xml'}
SAMPLE = open(os.path.join(HERE, 'sample.md'), encoding='utf-8').read()
result = {}  # name of this server -> what the page found there
ELSEWHERE, KEY = 'tridrake.test', 'only-for-this-test'


class Server(http.server.BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'

    def log_message(self, *a): pass

    def reply(self, status, kind, body):
        self.send_response(status)
        self.send_header('Content-Type', kind + '; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        # as src/serve/server.cpp, but the tests show the page in a frame
        self.send_header('Content-Security-Policy', "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' blob:; connect-src 'self' https://mcp.exa.ai; frame-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")
        self.end_headers()
        self.wfile.write(body)

    def json(self, status, j): self.reply(status, 'application/json', json.dumps(j).encode())

    def locked(self):  # as src/serve/server.cpp with --api-key
        if not self.headers['Host'].startswith(ELSEWHERE) or self.headers['Authorization'] == 'Bearer ' + KEY: return False
        self.json(401, {'error': {'message': 'the API key is missing or wrong'}})
        return True

    def do_GET(self):
        path = self.path.split('?')[0]
        if path in FILES:
            with open(os.path.join(*FILES[path]), 'rb') as f: return self.reply(200, TYPES[FILES[path][1].split('.')[-1]], f.read())
        if path.startswith('/sample/') and path[8:] in documents.FILES: return self.reply(200, 'application/octet-stream', documents.FILES[path[8:]])
        if path == '/sample/asian.json': return self.json(200, {name: a[0] for name, a in documents.ASIAN.items()})
        if path == '/sample/good.txt': return self.reply(200, 'text/plain', documents.WORD_TEXT.encode())
        if path == '/v1/models':
            if self.locked(): return
            return self.json(200, {'object': 'list', 'data': [{'id': 'stand-in', 'context_length': 131072, 'architecture': {'input_modalities': ['text', 'image']}, 'default_reasoning_effort': 'high'}]})
        self.json(404, {'error': {'message': 'there is nothing at ' + path}})

    def do_POST(self):
        body = self.rfile.read(int(self.headers['Content-Length']))
        if self.path == '/result':
            result[self.headers['Host'].split(':')[0]] = json.loads(body)
            return self.json(200, {})
        if self.locked(): return
        q = json.loads(body)
        last = q['messages'][-1]['content']
        text = last if isinstance(last, str) else last[-1]['text']
        summary, whole, finish = text.startswith('There is hardly any room left'), json.dumps(q['messages']), 'stop'
        if summary: # what the chat says decides how it goes; the thinking level has to be the one of the chat, see compact() in page.js
            if '/no-summary' in whole: return self.json(400, {'error': {'message': 'no summary today'}})
            if '/search-summary' in whole and 'at most 1,500 words' in text: return self.search(q, 0, 1)
            if '/cut-summary' in whole or '/long-summary' in whole and 'at most 1,500 words' in text: finish = 'length'
            text = '/fast' if '/slow-summary' not in whole else ''
        elif '/search' in whole and q.get('tools'): # asks for as many rounds of searches as the last question says
            at = max(i for i, m in enumerate(q['messages']) if m['role'] == 'user')
            asked, done = json.dumps(q['messages'][at]), sum('tool_calls' in m for m in q['messages'][at:])
            wanted = re.search(r'/search( \d+)?', asked)
            if wanted and done < int(wanted[1] or 1): return self.search(q, done, 2 if '/twice' in asked else 1)
            if wanted: text = 'echo /fast'
        elif '/only-short' in text and len(q['messages']) > 2: text = 'too long'
        if 'too long' in text: return self.json(400, {'error': {'message': 'prompt is too long: 140000 tokens > 131072 maximum'}})
        if 'refuse' in text: return self.json(400, {'error': {'message': 'this is not a picture that Windows can read'}})
        self.begin()
        try:
            self.stream(q, text, summary, finish)
        except OSError:
            pass  # the page stopped the answer

    def begin(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.close_connection = True

    def search(self, q, done, calls):  # the model wants to search: in pieces, as src/serve/openai.cpp sends them
        self.begin()
        self.say('reasoning_content', 'I should look that up.', 0)
        for i in range(calls):
            say = lambda c: self.event({'choices': [{'index': 0, 'delta': {'tool_calls': [{'index': i, **c}]}, 'finish_reason': None}]})
            say({'id': f'call_{done}_{i}', 'type': 'function', 'function': {'name': 'web_search', 'arguments': ''}})
            for part in ('{"query": "', ('cats ', 'dogs ')[i] + str(done + 1), '"}'): say({'function': {'arguments': part}})
        self.event({'choices': [{'index': 0, 'delta': {}, 'finish_reason': 'tool_calls'}]})
        self.event({'choices': [], 'usage': {'prompt_tokens': 1000, 'completion_tokens': 20, 'total_tokens': 1020}})
        self.wfile.write(b'data: [DONE]\n\n')

    def event(self, j):
        self.wfile.write(b'data: ' + json.dumps(j).encode() + b'\n\n')
        self.wfile.flush()

    def say(self, key, text, pause):
        for i in range(0, len(text), 9):
            self.event({'choices': [{'index': 0, 'delta': {key: text[i:i + 9]}, 'finish_reason': None}]})
            time.sleep(pause)

    def stream(self, q, text, summary, finish):
        self.event({'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': ''}, 'finish_reason': None}]})
        fast = 0 if '/fast' in text else 0.02
        if 'document' in text:
            for n in range(0, 60001, 6000):
                self.event({'choices': [], 'prompt_progress': {'total': 60000, 'cache': 0, 'processed': n, 'time_ms': n // 10}})
                time.sleep(20 * fast)
        if 'break' in text: return self.say('content', 'Half an ans', 0)
        if q['reasoning_effort'] != 'none': self.say('reasoning_content', 'The user wants to know something. I should think about it for a while, in **two** steps.\n\n1. Read\n2. Answer', fast)
        if 'wait' in text:
            while True:
                self.say('content', 'And so on. ', 0.05)
        if summary: self.say('content', f'**Summary** of {len(q["messages"]) - 1} messages, {q["reasoning_effort"]}, {q["max_tokens"]}' + (', with tools' if q.get('tools') else '') + ('' if fast == 0 else '. And so on' * 99), fast)
        else: self.say('content', '```json\n' + json.dumps(q) + '\n```' if 'echo' in text else SAMPLE, fast)
        self.event({'choices': [{'index': 0, 'delta': {}, 'finish_reason': finish}]})
        used, wrote = (int((re.search(f'/{word} (\\d+)', text) or [0, n])[1]) for word, n in (('used', 1545), ('wrote', 345)))
        self.event({'choices': [], 'usage': {'prompt_tokens': used - wrote, 'completion_tokens': wrote, 'total_tokens': used},
                    'timings': {'cache_n': 100, 'prompt_n': 1100, 'prompt_ms': 1000, 'prompt_per_second': 1100.4, 'predicted_n': 345, 'predicted_ms': 5000, 'predicted_per_second': 69.0}})
        self.wfile.write(b'data: [DONE]\n\n')


class Quiet(http.server.ThreadingHTTPServer):
    def handle_error(self, request, address):
        if not isinstance(sys.exc_info()[1], OSError): super().handle_error(request, address)  # a browser may leave at any time


def test():
    sys.stdout.reconfigure(encoding='utf-8')
    edge = next((e for e in (os.path.join(os.environ.get(v, ''), 'Microsoft', 'Edge', 'Application', 'msedge.exe') for v in ('ProgramFiles(x86)', 'ProgramFiles')) if os.path.exists(e)), None)
    if not edge: sys.exit('Edge was not found')
    server = Quiet(('127.0.0.1', 0), Server)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    runs = []
    for name in ('127.0.0.1', ELSEWHERE):  # at the same time
        profile = tempfile.mkdtemp(prefix='tridrake-page-')
        runs.append((name, profile, subprocess.Popen(
            [edge, '--headless=new', '--no-first-run', '--disable-extensions', '--disable-sync', f'--host-resolver-rules=MAP {ELSEWHERE} 127.0.0.1', '--user-data-dir=' + profile,
             f'http://{name}:{server.server_port}/test'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)))
    end = time.time() + 95
    while len(result) < len(runs) and time.time() < end: time.sleep(0.1)
    for _, profile, p in runs:
        subprocess.run(['taskkill', '/pid', str(p.pid), '/t', '/f'], capture_output=True)  # its helpers too
        p.wait()
        for _ in range(20):
            shutil.rmtree(profile, ignore_errors=True)
            if not os.path.exists(profile): break
            time.sleep(0.25)
    good = True
    for name, _, _ in runs:
        r = result.get(name, {'failed': 1, 'lines': ['FAILED the page did not finish its tests']})
        good = good and not r['failed']
        print(f'--- at http://{name}')
        for line in r['lines']: print(line)
    sys.exit(0 if good else 1)


if '--test' in sys.argv: test()
port = int(sys.argv[1]) if len(sys.argv) > 1 else 8490
print(f'http://127.0.0.1:{port}', flush=True)
Quiet(('127.0.0.1', port), Server).serve_forever()
