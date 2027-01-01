"""Updates of the real tridrake.exe from made-up releases on a server of this script, in folders of its own. No model, no internet. About half a minute.
usage: check.py <tridrake.exe> <folder with its DLLs>[;<another>]      scripts/test.ps1 -Unit runs it"""
import hashlib, http.server, os, re, shutil, subprocess, sys, tempfile, threading, time, zipfile
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
EXE, DLLS = sys.argv[1], sys.argv[2]
TOP = tempfile.mkdtemp(prefix='tridrake update ü ')  # a path with a space and a letter that is not English
bad = 0
def check(what, good, more=''):
    global bad
    bad += not good
    print(('ok     ' if good else 'FAILED ') + what + (f'   [{more}]' if more else ''), flush=True)

release = {}  # what the server has: version, files of a release; hang: seconds before it answers
class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def answer(self, body):
        asked.append((self.command, self.path, self.headers.get('User-Agent')))
        time.sleep(release.get('hang', 0))
        if self.path == '/latest' and 'version' in release:
            self.send_response(302); self.send_header('Location', f'http://127.0.0.1:{PORT}/tag/v' + release['version']); self.send_header('Content-Length', '0'); self.end_headers(); return
        data = release.get('files', {}).get(self.path.rsplit('/', 1)[-1])
        if data is None or not self.path.startswith('/download/v' + release.get('version', '?') + '/'): self.send_response(404); self.send_header('Content-Length', '0'); self.end_headers(); return
        self.send_response(200); self.send_header('Content-Length', str(len(data))); self.end_headers()
        if body: self.wfile.write(data[:len(data) // 2] if release.get('cut') and len(data) > 1000 else data)
    def do_HEAD(self): self.answer(False)
    def do_GET(self): self.answer(True)
asked = []
class Server(http.server.ThreadingHTTPServer):
    def handle_error(self, *a): pass  # TriDrake no longer waits for this answer
server = Server(('127.0.0.1', 0), Handler); PORT = server.server_port
threading.Thread(target=server.serve_forever, daemon=True).start()

def package(folder, files):
    for name, data in files.items():
        p = os.path.join(folder, name); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(data)
    lines = ''.join(f'{hashlib.sha256(d).hexdigest()}  {n}\n' for n, d in sorted(files.items()))
    open(os.path.join(folder, 'package-files.txt'), 'wb').write(lines.encode())
def publish(version, files, sum=None, **more):
    name = f'tridrake-{version}-windows-arm64'; folder = os.path.join(TOP, 'made', name)
    shutil.rmtree(os.path.join(TOP, 'made'), ignore_errors=True); package(folder, files)
    if more.pop('lost', None): os.remove(os.path.join(folder, 'docs', 'NEW.md'))
    path = os.path.join(TOP, 'made.zip')
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for at, _, names in os.walk(folder):
            for n in names: p = os.path.join(at, n); z.write(p, os.path.relpath(p, os.path.dirname(folder)))
    data = open(path, 'rb').read(); release.clear()
    release.update(version=version, files={name + '.zip': data, name + '.zip.sha256': f'{sum or hashlib.sha256(data).hexdigest()}  {name}.zip\n'.encode()}, **more)
def tree(folder): return {os.path.relpath(os.path.join(a, n), folder).replace('\\', '/'): hashlib.sha256(open(os.path.join(a, n), 'rb').read()).hexdigest() for a, _, ns in os.walk(folder) for n in ns}

exe = open(EXE, 'rb').read()
dlls = {}
for folder in DLLS.split(';'):
    for n in os.listdir(folder):
        if n.lower() in ('llama.dll', 'ggml.dll', 'ggml-base.dll', 'ggml-cpu.dll'): dlls.setdefault(n, open(os.path.join(folder, n), 'rb').read())
OLD = {'tridrake.exe': exe, **dlls, 'old.dll': b'old', 'docs/OLD.md': b'old', 'README.md': b'old'}
NEW = {'tridrake.exe': exe + b'\0' * 16, **dlls, 'new.dll': b'new', 'docs/NEW.md': b'new', 'README.md': b'new'}  # the same program, but another file
MINE = {'models/model.gguf': b'not a model', 'tridrake.json': b'{"model": "models/model.gguf", "gpu": true}', 'docs/mine.txt': b'mine'}
HERE = os.path.join(TOP, 'TriDrake')
def fresh():
    shutil.rmtree(HERE, ignore_errors=True); package(HERE, OLD)
    for n, d in MINE.items(): p = os.path.join(HERE, n); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, 'wb').write(d)
    asked.clear()
def run(*options, say='', ask=True, **env):
    t = time.time()
    r = subprocess.run([os.path.join(HERE, 'tridrake.exe'), *options], input=say.encode(), capture_output=True, timeout=120, cwd=TOP,
                       env={**os.environ, 'TRIDRAKE_TEST_UPDATES': f'http://127.0.0.1:{PORT}', 'TRIDRAKE_FRONT': '0', **({'TRIDRAKE_TEST_ASK': '1'} if ask else {}), **env})
    return r.returncode, r.stderr.decode('utf-8', 'replace').replace('\r', ''), time.time() - t
h = lambda files: {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}
def old_version(): t = tree(HERE); t.pop('package-files.txt'); return t == h({**OLD, **MINE})
def new_version(): t = {n: s for n, s in tree(HERE).items() if not n.startswith('previous-version/')}; t.pop('package-files.txt'); return t == h({**NEW, **MINE})

try:
    fresh(); release.update(version='0.0.1')
    code, said, _ = run('--update'); own = re.search(r'TriDrake (\S+) is the newest version', said)
    check('--update with the newest version says so', code == 0 and own and old_version(), said.strip()); own = own[1]
    check('it asks one question and says nothing about this computer', asked == [('HEAD', '/latest', 'TriDrake')], asked)
    publish('99.1.0', NEW)
    fresh(); code, said, _ = run('--update', say='n\n'); check('--update and no', code == 0 and 'nothing was changed' in said and old_version() and len(asked) == 1)
    fresh(); code, said, _ = run('--update', say=''); check('--update and nobody answers', code == 0 and old_version())
    fresh(); code, said, _ = run('--update', say='y\n'); check('--update and yes', code == 0 and '99.1.0 is in place' in said and new_version(), said.strip().splitlines()[-1])
    left = sorted(tree(os.path.join(HERE, 'previous-version'))); check('the old version waits, and the download is gone', left == sorted([*OLD, 'package-files.txt']) and not os.path.exists(os.path.join(HERE, 'tridrake-update')))
    # at the start
    fresh(); code, said, _ = run(say='n\n'); check('at the start it asks, and goes on after a no', 'Update now?' in said and 'is not a model file' in said and old_version())
    fresh(); code, said, _ = run(say='y\n'); check('after a yes the new version does the work', '99.1.0 is in place' in said and said.count('Update now?') == 1 and said.count('is not a model file') == 1 and code == 1 and new_version(), said.strip().splitlines()[-1])
    fresh(); run(say='s\n'); code, said, _ = run(say='y\n'); os.remove(os.path.join(HERE, 'skipped-version.txt')); check('a skipped version is not asked about again', 'Update now?' not in said and old_version())
    fresh(); run(say='s\n'); publish('99.1.1', NEW); code, said, _ = run(say='n\n'); check('the one after it is', '99.1.1 is out' in said)
    for what, options, more in (('without a window', [], {'ask': False}), ('with --no-update-check', ['--no-update-check'], {}), ('with a single question', ['Hello'], {}), ('with --check', ['--check'], {})):
        fresh(); code, said, _ = run(*options, say='y\n', **more); check(f'{what} it asks nobody, not even GitHub', 'Update now?' not in said and not asked and old_version())
    fresh(); release['hang'] = 6; code, said, t = run(say='y\n'); check('if GitHub is slow, it starts after two seconds at most', 'Update now?' not in said and t < 4, f'{t:.1f} s')
    release.clear(); fresh(); code, said, t = run(say='y\n'); check('without a release it just starts', 'Update now?' not in said and 'is not a model file' in said)
    code, said, _ = run('--update', TRIDRAKE_TEST_UPDATES='http://127.0.0.1:9'); check('--update without internet says so', code == 1 and 'does not answer' in said)
    # what can go wrong
    publish('99.1.0', NEW, sum='0' * 64); fresh(); code, said, _ = run('--update', say='y\n'); check('a wrong checksum', code == 1 and 'checksum is wrong' in said and old_version())
    publish('99.1.0', NEW, cut=True); fresh(); code, said, _ = run('--update', say='y\n'); check('an interrupted download', code == 1 and 'stays as it was' in said and old_version(), said.strip().splitlines()[-1])
    publish('99.1.0', NEW, lost=True); fresh(); code, said, _ = run('--update', say='y\n'); check('a package in which a file is missing', code == 1 and 'something is missing' in said and old_version())
    publish('99.1.0', {**NEW, 'tridrake.exe': b'MZ not a program'}); fresh(); code, said, _ = run('--update', say='y\n'); check('a new version that does not start', code == 1 and 'does not start' in said and old_version())
    publish('99.1.0', {**NEW, 'models/model.gguf': b'theirs'}); fresh(); code, said, _ = run('--update', say='y\n'); check('a package that would replace the models', code == 1 and old_version())
    publish('99.1.0', NEW); fresh()
    with open(os.path.join(HERE, 'docs', 'OLD.md')): code, said, _ = run('--update', say='y\n')
    check('a file that another program has open', code == 1 and 'in use' in said and old_version(), said.strip().splitlines()[-1])
    fresh(); other = subprocess.Popen([os.path.join(HERE, 'tridrake.exe'), '--update'], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env={**os.environ, 'TRIDRAKE_TEST_UPDATES': f'http://127.0.0.1:{PORT}'})
    time.sleep(1); code, said, _ = run('--update', say='y\n'); check('another TriDrake runs from this folder', code == 1 and 'another TriDrake is running' in said and old_version())
    asked.clear(); code, said, _ = run(say='y\n'); check('then it does not ask at the start either', 'Update now?' not in said and not asked)
    other.communicate(b'n\n')
    fresh(); os.remove(os.path.join(HERE, 'package-files.txt')); code, said, _ = run('--update', say='y\n'); check('a build from source is never changed', code == 1 and 'does not come from a package' in said and not asked)
finally:
    server.shutdown(); shutil.rmtree(TOP, ignore_errors=True)
print(f'{bad} failed'); sys.exit(1 if bad else 0)
