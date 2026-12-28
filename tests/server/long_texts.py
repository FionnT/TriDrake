"""Texts so long that the GPU hands layers to the NPU while they are read and takes them back before it writes (docs/GPU.md). Here that happens between
conversations that wait, pictures, clients that leave and a server that ends. check.py starts the server and calls the parts:
    check.py <tridrake.exe> long <log file>      scripts/test.ps1 -Long, about 8 minutes"""
import re, threading, time

chat = check = leave_after = pages = said = show = user = None  # set by check.py
CODES = {'A': '4471-walnut', 'B': '9026-marble', 'C': '3158-saffron', 'D': '7730-indigo'}
SECOND = '6602-cedar'
talks = {}
seconds = 80  # for the first long text; larger models take longer


def text(name, letters=185000):
    """about 60,000 tokens. Each name begins at another page, so that no two texts have the same beginning"""
    start = 9000 * (1 + 'ABCDE'.index(name))
    all_pages, k = '', 0
    while len(all_pages) < letters:
        k += 1
        all_pages += f'\n\n# Copy {name}{k}\n\n' + pages(start if k == 1 else 0, 104000)
    return all_pages[:letters]


def question(name, instructions=True):
    """without instructions the layers change hands at once; with them the reader stops where they end first, which takes 2 to 3 seconds"""
    t = text(name)
    return ([{'role': 'system', 'content': f'You answer questions about document {name}. ' + pages(0, 6000)}] if instructions else []) + [user(t[:90000] + f'\n\nThe secret code is {CODES[name]}.\n\n' + t[90000:] + '\n\nWhat is the secret code? Answer with the code only.')]


def turn(what, name, new, *expected, known_before=None):
    """one more question in a conversation; all that was read or written before must still be known"""
    t = time.time()
    talk = talks.get(name, ([], 0))
    messages = talk[0] + new
    a, u, known, _ = chat(messages)
    answer = a['content'].lower()
    enough = known == talk[1] if known_before is None else known_before(known, u['prompt_tokens'])
    check(what, enough and all(e in answer for e in expected), f"{known} of {u['prompt_tokens']} known, {time.time() - t:.1f} s: {a['content'][:80]!r}")
    talks[name] = messages + [a], u['prompt_tokens'] + u['completion_tokens']


def hello(what, most):
    t = time.time()
    a, _, _, _ = chat([user('What is 17 + 25? Answer with the number only.')])
    check(what, '42' in a['content'] and time.time() - t < most, f"{time.time() - t:.1f} s: {a['content'][:60]!r}")


def wait_for(what, most=100):
    end = time.time() + most
    while not what() and time.time() < end: time.sleep(0.2)
    return what()


def handovers(): return len(re.findall(r'[1-9]\d* of them alone', said())), said().count('the GPU has all layers again')


def ready():
    end = time.time() + 120
    while ' on the NPU and GPU, in ' not in said() and time.time() < end:
        chat([user('The number is %d. ' % time.time() + pages(0, 9000) + 'Say OK.')], max_tokens=3)
    check('NPU and GPU read', ' on the NPU and GPU, in ' in said())


def first_text():
    global seconds
    before, t = handovers(), time.time()
    turn('a long text', 'A', question('A'), CODES['A'], known_before=lambda known, all: known < 100)
    seconds = time.time() - t
    after = handovers()
    check('layers went to the NPU and came back', after[0] == before[0] + 1 and after[1] == before[1] + 1, f'{before} -> {after}')
    hello('a small question while it waits', 10)


def clients_that_leave():
    before = handovers()
    leave_after(1.2, question('D', False))  # the layers are just changing hands
    hello('a small question after a client left during the change', seconds / 2)
    check('it did leave during the change', handovers()[0] == before[0] + 1, f'{before} -> {handovers()}')
    leave_after(seconds * 0.4, question('B'))  # in the middle of the text
    check('no layer stayed away', wait_for(lambda: handovers()[0] == handovers()[1]), handovers())
    turn('the same text goes on where the client left it', 'B', question('B'), CODES['B'], known_before=lambda known, all: 10000 < known < all)
    leave_after(seconds * 0.4, question('D'))
    hello('a small question after a client left while the text was read', seconds / 2)  # this makes the reader forget its half of the text


def conversations_that_waited():
    turn('back to the first conversation', 'A', [user('What was the secret code? Answer with the code only.')], CODES['A'])
    turn('a picture in it', 'A', [show('Which color is the left half of this picture, and which the right half? Answer like this: left=..., right=...')], 'left=red', 'right=blue')
    turn('back to the second one', 'B', [user('What was the secret code? Answer with the code only.')], CODES['B'])


def another_long_text():
    t = text('E', 175000)
    new = user('Here is a second document.\n\n' + t[:120000] + f'\n\nThe second code is {SECOND}.\n\n' + t[120000:] + '\n\nName the secret code of the first document and the second code, nothing else.')
    before = handovers()
    turn('a second long text in the first conversation', 'A', [new], CODES['A'], SECOND)
    check('layers changed hands for it', handovers()[0] == before[0] + 1, f'{before} -> {handovers()}')
    turn('the other conversation has waited meanwhile', 'B', [user('And once more, the code only.')], CODES['B'])


def two_at_once():
    small = threading.Thread(target=lambda: (time.sleep(5), hello('a small question that arrives during a long text', seconds * 2)))
    small.start()
    turn('the long text that was read meanwhile', 'C', question('C'), CODES['C'], known_before=lambda known, all: known < 100)
    small.join()
    leave_after(3, talks['C'][0] + [user('Write a very long story about a lighthouse.')])
    turn('after a client left during the answer', 'C', [user('What was the secret code? Answer with the code only.')], CODES['C'], known_before=lambda known, all: known > all - 100)


def the_end_during_a_change():
    """check.py asks the server to end as soon as this is back"""
    check('every handover was undone', handovers()[0] == handovers()[1] >= 6, handovers())
    threading.Thread(target=lambda: leave_after(60, question('D', False)), daemon=True).start()
    time.sleep(1.2)


def afterwards(log):
    rest = log[log.rfind(' of them alone'):]
    check('it was asked to end during the change', 'giving back the memory' in rest and rest.count('batch of') < 3, f"{rest.count('batch of')} batches read after it")
    check('and first the GPU got its layers back', handovers()[0] == handovers()[1] >= 7, handovers())
    problems = re.findall('.*(?:failed|goes on|graphics memory for).*', log)
    check('no reader and no writer failed', not problems, problems[:3])


PARTS = [ready, first_text, clients_that_leave, conversations_that_waited, another_long_text, two_at_once, the_end_during_a_change]
