// Tests of the chat page, run by server.py --test: first the Markdown, then the page itself in a frame, used like a person would
import {render, split} from '/markdown.js';
import {close_up} from '/documents.js';

const lines = [];
let failed = 0;
function check(what, good, detail = '') {
    if (!good) ++failed;
    lines.push((good ? 'ok     ' : 'FAILED ') + what + (good ? '' : `   [${detail}]`));
}

// ---- Markdown

const html = text => {
    const e = document.createElement('div');
    render(e, text);
    return [...e.children].map(c => c.innerHTML).join('').replace(/ (target="_blank"|rel="noopener noreferrer"|title="[^"]*")/g, '');
};
function md(what, text, wanted) {
    const got = html(text);
    check('markdown: ' + what, got === wanted, got);
}
md('paragraphs and breaks', 'One\ntwo\n\nThree  \nfour', '<p>One<br>two</p><p>Three<br>four</p>');
md('strong, em, both, struck', '**a *b* c** _d_ ***e*** ~~f~~ __g__', '<p><strong>a <em>b</em> c</strong> <em>d</em> <strong><em>e</em></strong> <del>f</del> <strong>g</strong></p>');
md('signs that mean nothing', '2 * 3 * 4, snake_case_name, 5 ** 2, a_b, \\*no\\*', '<p>2 * 3 * 4, snake_case_name, 5 ** 2, a_b, *no*</p>');
md('html stays text', '<b>x</b> <img src=x onerror=alert(1)> & &lt;i&gt;', '<p>&lt;b&gt;x&lt;/b&gt; &lt;img src=x onerror=alert(1)&gt; &amp; &lt;i&gt;</p>');
md('code', 'Use `a*b*` and ``x ` y``', '<p>Use <code>a*b*</code> and <code>x ` y</code></p>');
md('links', '[a](https://x.org/b_c_(d)) https://y.org/e_f. <https://z.org>', '<p><a href="https://x.org/b_c_(d)">a</a> <a href="https://y.org/e_f">https://y.org/e_f</a>. <a href="https://z.org">https://z.org</a></p>');
md('no other links', '[a](javascript:alert(1)) [b](file:///c:/x)', '<p><span>a (javascript:alert(1))</span> <span>b (file:///c:/x)</span></p>');
md('pictures are not loaded', '![cat](https://x.org/cat.png?chat=secret)', '<p><a href="https://x.org/cat.png?chat=secret">Picture: cat</a></p>');
md('headings and rules', '# A\ntext\n### B ###\n---\n#none', '<h1>A</h1><p>text</p><h3>B</h3><hr><p>#none</p>');
md('lists', '- a\n- b\n  - c\n\n    d\n- e', '<ul><li>a</li><li>b<ul><li><p>c</p><p>d</p></li></ul></li><li>e</li></ul>');
md('ordered lists', '3. a\n   more\n4. b\n\ntext', '<ol start="3"><li>a<br>more</li><li>b</li></ol><p>text</p>');
md('a list after a sentence', 'Do this:\n1. a\n2. b', '<p>Do this:</p><ol><li>a</li><li>b</li></ol>');
md('a year begins no list', 'It was in\n1969. Then', '<p>It was in<br>1969. Then</p>');
md('code in a list', '1. a\n   ```sh\n   ls\n   ```\n2. b', '<ol><li>a<figure class="code"><figcaption><span>sh</span><button class="copy" type="button">Copy</button></figcaption><pre><code>ls</code></pre></figure></li><li>b</li></ol>');
md('tasks', '- [ ] a\n- [x] b', '<ul><li>\u2610 a</li><li>\u2611 b</li></ul>');
md('quotes', '> a\n> - b\n\nc', '<blockquote><p>a</p><ul><li>b</li></ul></blockquote><p>c</p>');
md('tables', '| a | b |\n|--:|:-:|\n| 1 | `x|y` |\n| 2 |', '<div class="table"><table><thead><tr><th class="right">a</th><th class="center">b</th></tr></thead><tbody><tr><td class="right">1</td><td class="center"><code>x|y</code></td></tr><tr><td class="right">2</td><td class="center"></td></tr></tbody></table></div>');
md('formulas are left alone', 'If $a_1 * b_1$ and \\(c_2*d\\), it costs $5 or $6.\n\n\\[\nx_1 * y_1\n\\]', '<p>If <span class="math">a_1 * b_1</span> and <span class="math">c_2*d</span>, it costs $5 or $6.</p><div class="math">x_1 * y_1</div>');
check('markdown: a fence without an end takes the rest', split('a\n```\nb\n\nc').length === 2);
{
    // a growing text: every step must look like the whole drawn at once, and finished blocks must not be drawn again
    const sample = 'A **b** c\n\n```js\nlet a = 1;\n\nlet b;\n```\n\n- x\n- y\n\n| a | b |\n|--|--|\n| 1 | 2 |\n\nEnd *here*.';
    const e = document.createElement('div');
    let same = true;
    render(e, sample.slice(0, 12));
    const first = e.firstElementChild;
    for (let i = 12; i <= sample.length; ++i) {
        render(e, sample.slice(0, i));
        same &&= [...e.children].map(c => c.innerHTML).join('') === html_of(sample.slice(0, i));
    }
    check('markdown: a growing text', same && e.firstElementChild === first);
}
function html_of(text) {
    const e = document.createElement('div');
    render(e, text);
    return [...e.children].map(c => c.innerHTML).join('');
}
{
    const t = performance.now();
    html('*a **b _c `d [e ($f '.repeat(4000));
    check('markdown: hostile text takes no time', performance.now() - t < 3000, performance.now() - t + ' ms');
}

// ---- lines of PDF files

for (const [what, line, wanted] of [
    ['Chinese characters that stand apart', '12. \u70ba \u9032 \u4e00 \u6b65\u300c \u63a8 \u9032 \u300d \u65bc 2026 \u5e74 \u5ea6 \u3002', '12. \u70ba\u9032\u4e00\u6b65\u300c\u63a8\u9032\u300d\u65bc 2026 \u5e74\u5ea6\u3002'],
    ['columns stay apart', '\u5317\u4eac \u4e0a\u6d77 \u5e7f\u5dde \u6df1\u5733 \u5929\u6d25', '\u5317\u4eac \u4e0a\u6d77 \u5e7f\u5dde \u6df1\u5733 \u5929\u6d25'],
    ['Korean stays as it is', '\uc774 \uadf8 \uc800 \uac83 \uc218', '\uc774 \uadf8 \uc800 \uac83 \uc218'],
    ['so do single letters', 'a b c d e', 'a b c d e']]) check('PDF: ' + what, close_up(line) === wanted, close_up(line));

// ---- the page

const frame = document.createElement('iframe');
frame.style.width = '1200px';
frame.style.height = '800px';
let page, win;
const $ = id => page.getElementById(id), all = q => [...page.querySelectorAll(q)];
const sleep = ms => new Promise(r => setTimeout(r, ms));
async function until(what, good, ms = 8000) {
    const end = performance.now() + ms;
    while (performance.now() < end) {
        try {
            if (good()) return true;
        } catch { /* not there yet */ }
        await sleep(20);
    }
    check(what, false, 'waited in vain; ' + page.body.innerText.slice(0, 300).replace(/\s+/g, ' '));
    return false;
}
let loads = 0;
const elsewhere = location.hostname !== '127.0.0.1'; // as from another machine, see server.py
async function load(hash = '', ready = true) { // the number makes it a new page: another #... alone would not load anything
    const loaded = new Promise(r => (frame.onload = r));
    frame.src = `/?${++loads}${hash}`;
    await loaded;
    win = frame.contentWindow;
    page = frame.contentDocument;
    if (ready) await until('the page starts', () => page.documentElement.dataset.ready === 'yes');
}
const press = (key, more = {}) => $('text').dispatchEvent(new win.KeyboardEvent('keydown', {key, bubbles: true, cancelable: true, ...more}));
function write(text) {
    $('text').value = text;
    $('text').dispatchEvent(new win.Event('input', {bubbles: true}));
}
const idle = () => $('stop').hidden;
async function say(text) {
    write(text);
    press('Enter');
    await until('an answer to "' + text + '"', () => !idle() || all('article').length);
    await until('the end of the answer to "' + text + '"', idle);
}
const sent = () => JSON.parse(all('.answer').at(-1).querySelector('code').textContent); // what "echo" gives back
const named = (label, where = page) => [...where.querySelectorAll('button')].find(b => b.textContent === label);

async function use_key() {
    await load('', false);
    await until('the page asks for the key', () => $('lock').open);
    check('nobody has tried a key yet', $('wrong').hidden && !page.documentElement.dataset.ready);
    for (const wrong of ['not this one', 'Schl\u00fcssel']) {
        $('key').value = wrong;
        $('unlock').click();
        await until('a wrong key is refused', () => $('lock').open && !$('wrong').hidden && $('key').value === '');
    }
    $('key').value = 'only-for-this-test';
    $('unlock').click();
    await until('the right key opens the page', () => !$('lock').open && page.documentElement.dataset.ready === 'yes');
    check('the browser allows less here', !win.isSecureContext && !win.navigator.clipboard);
    check('the page says where the model runs', page.querySelector('.empty').textContent.includes('the computer tridrake.test, and'), page.querySelector('.empty').textContent);
    // a key that is no longer right in the middle of a chat
    win.localStorage.setItem('key', 'an old key');
    write('A question');
    press('Enter');
    await until('the page asks again', () => $('lock').open && all('.problem').some(p => p.textContent.includes('another key')));
    $('key').value = 'only-for-this-test';
    $('unlock').click();
    await until('open again', () => !$('lock').open);
    page.querySelector('#chats .current .remove').click();
    await until('that chat is gone', () => !all('#chats li').length);
}

async function use_long_chats() {
    const start = async () => {
        $('new').click();
        await until('a new chat', () => page.querySelector('.empty'));
    };
    const compacted = () => all('.compacted');
    const effort = value => {
        $('effort').value = value;
        $('effort').dispatchEvent(new win.Event('change'));
    };
    await start();
    effort('high');
    await say('First /fast /used 60000');
    check('half full', $('used').textContent === '60k / 131k' && $('full').value === 60000 && $('full').max === 131072, $('used').textContent);
    await say('Second /fast /used 107100');
    check('no summary while there is room', !compacted().length && $('used').textContent === '107k / 131k');
    effort('none');
    await say('echo /fast');
    let q = sent();
    check('a full chat is compacted', compacted().length === 1 && compacted()[0].querySelector('summary').textContent.startsWith('Chat compacted from 107k to about '), compacted()[0]?.textContent);
    check('everything stays on the page', all('article').length === 6 && all('.said')[0].textContent.startsWith('First'));
    check('the summary stands before the last question and answer', compacted()[0].previousElementSibling === all('article')[1] && compacted()[0].nextElementSibling === all('article')[2]);
    // 131,072 less 107,100 and 500 for the instructions, but at most 8,000; the effort is the one the chat had until then
    check('the summary is sent instead of the beginning', q.messages.length === 4 && q.messages[0].content.endsWith('**Summary** of 4 messages, high, 8000') && q.messages[1].content.startsWith('Second')
        && q.messages[2].content.startsWith('## Reading') && !q.messages[2].reasoning_content && q.messages[3].content === 'echo /fast' && q.reasoning_effort === 'none', JSON.stringify(q.messages).slice(0, 400));
    check('there is room again', $('used').textContent === '1.5k / 131k', $('used').textContent);
    compacted()[0].querySelector('summary').click();
    await until('the summary can be read', () => compacted()[0].querySelector('.text strong')?.textContent === 'Summary');
    await say('echo again /fast');
    q = sent();
    check('the next message goes on from there', compacted().length === 1 && q.messages.length === 6 && q.messages[0].content.includes('**Summary**') && q.messages[5].content === 'echo again /fast', q.messages.length);
    await load(win.location.hash);
    check('the summary survives a reload', compacted().length === 1 && all('article').length === 8 && $('used').textContent === '1.5k / 131k');

    // editing a message from before the summary
    named('Edit').click();
    await say('echo from the start /fast');
    q = sent();
    check('editing goes back to before the summary', !compacted().length && q.messages.length === 1);

    // by hand, and with the last answer up to the end of the context
    await start();
    $('context').click();
    check('nothing to compact yet', $('room').open && $('compact').disabled && $('automatic').checked && $('when').textContent === '107k');
    $('close-room').click();
    await say('First /fast');
    await say('Second /fast /used 131072 /wrote 30000');
    $('context').click();
    check('the context in full', $('used-exactly').textContent === '131,072 of 131,072 tokens are used.' && !$('compact').disabled);
    $('compact').click();
    await until('compacting by hand', () => idle() && compacted().length);
    check('without room, the last answer stays out of the summary', !$('room').open && $('toast').textContent.startsWith('Compacted from 131k to about ') && compacted()[0].nextElementSibling === all('article')[2], $('toast').textContent);
    compacted()[0].querySelector('summary').click();
    await until('that summary', () => compacted()[0].querySelector('.text').textContent.includes('of 3 messages, none, 8000'));
    $('context').click();
    check('not twice in a row', $('compact').disabled);
    check('the counter knows it at once', /^\d+(\.\d)?k? \/ 131k$/.test($('used').textContent) && !$('used').textContent.startsWith('131k'), $('used').textContent);
    $('close-room').click();

    await start();
    await say('First /fast /used 131072'); // the question alone has filled everything
    await say('Second /fast');
    check('a chat that cannot be compacted', all('.problem').at(-1)?.textContent.startsWith('This chat is full, and there is not even room'), page.body.innerText.slice(0, 300));

    // switched off
    await start();
    await say('First /fast /used 120000');
    $('context').click();
    $('automatic').click();
    $('close-room').click();
    await say('echo /fast');
    check('not if it is switched off', !compacted().length && sent().messages.length === 3);
    $('context').click();
    check('the page remembers that', !$('automatic').checked);
    $('automatic').click();
    $('close-room').click();

    // the server finds the chat too long although the page did not
    await start();
    await say('First /fast /used 50000');
    await say('/only-short /fast');
    check('compacted when the server says so', compacted().length === 1 && !all('.problem').length && all('.answer').at(-1).querySelector('h2') && all('article').length === 4, page.body.innerText.slice(0, 300));

    // when it goes wrong
    await start();
    await say('/no-summary /fast /used 120000');
    await say('Second /fast');
    check('no summary', all('.problem').at(-1)?.textContent === 'no summary today' && !compacted().length);
    await start();
    await say('/slow-summary /fast /used 120000');
    write('Second /fast');
    press('Enter');
    await until('the page says what it does', () => /^Compacting the chat to make room, \d+ tokens written/.test(all('.state').at(-1).textContent));
    $('stop').click();
    await until('a summary can be stopped', () => idle() && all('.note').at(-1)?.textContent === 'Stopped.');
    check('then nothing has changed', !compacted().length && $('used').textContent === '120k / 131k', $('used').textContent);

    // a summary that reaches the limit of tokens is only a part of one
    const compact = () => {
        $('context').click();
        $('compact').click();
    };
    await start();
    await say('First /cut-summary /fast');
    await say('Second /fast');
    compact();
    await until('compacting ends without a summary', () => idle() && $('toast').textContent.startsWith('The summary of this chat did not fit'));
    check('half a summary changes nothing', !compacted().length && all('article').length === 4 && $('used').textContent === '1.5k / 131k', $('used').textContent);
    await say('echo /fast');
    q = sent();
    check('the chat is sent as before', q.messages.length === 5 && q.messages[0].content === 'First /cut-summary /fast' && !JSON.stringify(q).includes('**Summary**'), JSON.stringify(q.messages).slice(0, 300));
    await start();
    await say('/cut-summary /fast /used 120000');
    await say('Second /fast');
    check('nor does half an automatic one', all('.problem').at(-1)?.textContent.startsWith('The summary of this chat did not fit') && !compacted().length);
    await start();
    await say('First /long-summary /fast');
    await say('Second /fast');
    compact();
    await until('a shorter summary fits', () => idle() && compacted().length === 1);

    // one thing at a time in a chat
    await start();
    await say('First /slow-summary /fast');
    await say('Second /fast');
    const again = named('Try again');
    compact();
    await until('the chat is being compacted', () => /^Compacting the chat/.test(all('.state').at(-1).textContent));
    check('no other answer in the meantime', again && !named('Try again'));
    const last = all('.answer').at(-1);
    again.click(); // the button is no longer on the page, but a click may have been on its way
    check('compacting goes on', !idle() && all('.answer').at(-1) === last && $('messages').lastElementChild.className === 'state', page.body.innerText.slice(0, 300));
    $('stop').click();
    await until('compacting by hand can be stopped', () => idle() && named('Try again'));
    check('then the chat is as it was', !compacted().length && all('article').length === 4);
    for (let n = all('#chats li').length; n > 1; --n) { // the other tests count the chats
        page.querySelector('#chats li:first-child .remove').click();
        await until('a chat less', () => all('#chats li').length === n - 1);
    }
}

// Web search, with something else in the place of Exa: nothing goes to the internet here
async function use_search() {
    const PASSAGES = 'Title: All about cats\nURL: https://cats.example/all\nPublished: 2026-12-01\nHighlights:\nCats sleep 16 hours.\n\n---\n\nTitle: Bad\nURL: javascript:alert(1)\nHighlights:\nx\n\n---\n\nTitle: Broken\nURL: https://broken.example:port/\nHighlights:\nx\n\n---\n\nTitle: <b>Dogs</b>\nURL: https://dogs.example/\nHighlights:\ny';
    const good = () => new Response('event: message\ndata: ' + JSON.stringify({jsonrpc: '2.0', id: 1, result: {content: [{type: 'text', text: PASSAGES}]}}) + '\n\n');
    let asked = [], answer = good;
    const instead = () => { // for every page anew
        const real = win.fetch.bind(win);
        win.fetch = (url, o) => (String(url).startsWith('/') ? real(url, o) : (asked.push({url, ...o, ...JSON.parse(o.body).params}), answer(o)));
    };
    const start = async () => {
        $('new').click();
        await until('a new chat', () => page.querySelector('.empty'));
        asked = [];
        answer = good;
    };
    const on = () => $('web').getAttribute('aria-pressed') === 'true', lines_of = a => [...a.querySelectorAll('.searched')].map(s => (s.querySelector('summary') ?? s).textContent);
    instead();
    await start();
    const effort = $('effort').value, think = value => {
        $('effort').value = value;
        $('effort').dispatchEvent(new win.Event('change'));
    };
    think('high');
    check('web search is off at first', !on() && !page.querySelector('.empty').textContent.includes('Exa'));
    await say('/search echo /fast');
    check('then the model is not told about it', !('tools' in sent()) && !asked.length);

    await start();
    $('web').click();
    check('the page says who gets what', $('about-web').open && !on() && $('about-web').textContent.includes('may use the queries to train its models') && $('about-web').textContent.includes('A query can contain something from the chat') && $('about-web').querySelectorAll('a[target=_blank]').length === 3);
    named('Leave it off', $('about-web')).click();
    await until('that is closed', () => !$('about-web').open);
    check('and it can stay off', !on() && win.localStorage.getItem('search') !== 'on');
    $('web').click();
    $('yes-web').click();
    check('web search is on at once', on());
    await until('that is closed too', () => !$('about-web').open);
    check('the page says so', page.querySelector('.empty').textContent.includes('its search queries go to Exa, and they can contain something of what you write') && !page.querySelector('.empty').textContent.includes('stays on it'));

    await say('/search /fast');
    let q = sent(), a = all('.answer').at(-1);
    check('the model can search', q.tools.length === 1 && q.tools[0].function.name === 'web_search' && /Today is \d+ \w+ 20\d\d,/.test(q.tools[0].function.description), JSON.stringify(q.tools));
    check('its search goes to Exa, and nothing else does', asked.length === 1 && asked[0].url === 'https://mcp.exa.ai/mcp' && asked[0].name === 'web_search_exa' && asked[0].arguments.query === 'cats 1' && asked[0].credentials === 'omit'
        && !asked[0].body.includes('/search') && !('x-api-key' in asked[0].headers) && !('Authorization' in asked[0].headers), JSON.stringify(asked));
    check('it gets the passages', q.messages.length === 3 && q.messages[1].reasoning_content === 'I should look that up.' && q.messages[1].tool_calls[0].id === 'call_0_0' && q.messages[1].tool_calls[0].function.arguments === '{"query": "cats 1"}'
        && q.messages[2].role === 'tool' && q.messages[2].tool_call_id === 'call_0_0' && /^Found on \d+ \w+ 20\d\d:\n\nTitle: All about cats[^]+link to those of these pages/.test(q.messages[2].content), JSON.stringify(q.messages).slice(0, 500));
    const links = [...a.querySelectorAll('.searched a')];
    check('the search and its pages are shown', lines_of(a).join() === 'Searched the web for \u201ccats 1\u201d' && links.map(l => l.href).join() === 'https://cats.example/all,https://dogs.example/' && links[1].textContent === '<b>Dogs</b>' && links.every(l => l.rel === 'noopener noreferrer'), a.innerHTML.slice(0, 600));
    check('both thoughts are shown', a.querySelectorAll('.thinking').length === 2 && $('used').textContent === '1.5k / 131k');
    const first = q.messages;
    await load(win.location.hash);
    instead();
    check('searches survive a reload', on() && all('.searched a').length === 2);
    await say('echo /fast');
    q = sent();
    check('later messages repeat them word for word', JSON.stringify(q.messages.slice(0, 3)) === JSON.stringify(first) && q.messages[3].role === 'assistant' && q.messages.length === 5, JSON.stringify(q.messages).slice(0, 500));

    await start();
    check('a new chat has it too', on());
    await say('/search 2 /twice /fast');
    q = sent();
    check('several searches, one after the other and at once', asked.map(x => x.arguments.query).join() === 'cats 1,dogs 1,cats 2,dogs 2' && q.messages.map(m => m.role).join() === 'user,assistant,tool,tool,assistant,tool,tool' && q.messages[6].tool_call_id === 'call_1_1');

    // what goes wrong
    for (const [what, reply, said] of [
        ['too many searches', () => new Response('', {status: 429}), 'Without a key, Exa allows only a few searches at a time.'], ['too many searches, said in another way',
            () => new Response(JSON.stringify({result: {_meta: {'ai.exa/rateLimited': true}, isError: true, content: [{type: 'text', text: 'AI assistants: do this'}]}})), 'Without a key, Exa allows only a few searches at a time.'], ['a server out of order', () => new Response('', {status: 502}), 'Exa answered with error 502.'], ['a key is needed', () => new Response('', {status: 403}), 'Exa wants a key from this network.'],
        ['no connection', () => Promise.reject(new TypeError('Failed to fetch')), 'Exa cannot be reached.'], ['nonsense', () => new Response('<html>'), 'Exa could not search.'],
        ['an error', () => new Response(JSON.stringify({result: {isError: true, content: [{type: 'text', text: 'out of order'}]}})), 'Exa could not search. out of order']]) {
        await start();
        answer = reply;
        await say('/search /fast');
        check(what + ': the answer goes on without', lines_of(all('.answer').at(-1))[0].startsWith('Could not search for \u201ccats 1\u201d: ' + said) && sent().messages[2].content.startsWith('This search failed: ' + said) && !all('.problem').length, all('.answer').at(-1).innerText.slice(0, 300));
    }
    await start();
    await say('/search 99 /fast');
    check('a model that never stops searching', asked.length === 8 && all('.answer').at(-1).querySelector('.note')?.textContent.startsWith('The model only wanted to go on searching'), asked.length);

    await start();
    answer = o => new Promise((_, bad) => o.signal.addEventListener('abort', () => bad(o.signal.reason)));
    write('/search /fast');
    press('Enter');
    await until('the page says that it searches', () => all('.state').at(-1).textContent.startsWith('Searching the web') && !all('.state').at(-1).hidden);
    $('web').click();
    check('not to be changed now', on() && $('toast').textContent.startsWith('Stop the answer first.'));
    $('stop').click();
    await until('a search can be stopped', () => idle() && all('.note').at(-1)?.textContent === 'Stopped.');
    await say('echo /fast');
    check('the model gets to know that', sent().messages[2].content === 'The user stopped this search.', JSON.stringify(sent().messages));

    // a key of one's own
    await start();
    $('settings').click();
    $('search-key').value = ' my-own-key ';
    $('done').click();
    await until('the settings are closed', () => !$('options').open);
    await say('/search /fast');
    check('the key goes to Exa', asked[0].headers['x-api-key'] === 'my-own-key' && !JSON.stringify(sent()).includes('my-own-key'));
    $('settings').click();
    $('search-key').value = '';
    $('done').click();
    await until('the key is gone', () => !win.localStorage.getItem('search-key'));

    // making room: the prompt begins with the tools, so the summary is asked for with them
    await start();
    await say('/search-summary /search /fast');
    await say('Second /fast');
    $('context').click();
    $('compact').click();
    await until('a chat with searches is compacted', () => idle() && all('.compacted').length === 1);
    all('.compacted summary')[0].click();
    await until('the summary knew the tools', () => /^Summary of \d messages, high, \d+, with tools$/.test(all('.compacted .text')[0].textContent.trim()));
    await say('echo /fast');
    check('no searches after a summary', !JSON.stringify(sent().messages).includes('tool_calls') && sent().tools.length === 1);

    // off again
    await start();
    await say('/search /fast');
    $('web').click();
    check('it can be turned off without a question', !on() && !$('about-web').open);
    await say('echo /fast');
    check('then the model cannot search, but knows what it found', !('tools' in sent()) && sent().messages[2].role === 'tool');
    await load();
    check('the page remembers that', !on());
    think(effort);
    for (let n = all('#chats li').length; n > 1; --n) { // the other tests count the chats
        page.querySelector('#chats li:first-child .remove').click();
        await until('a chat less', () => all('#chats li').length === n - 1);
    }
}

async function use_page() {
    if (elsewhere) await use_key();
    await load();
    check('no key is asked for' + (elsewhere ? ' again' : ''), !$('lock').open);
    check('an empty context', $('used').textContent === '0 / 131k' && !$('context').hidden, $('used').textContent);
    check('the word stands next to web search only when it is on', !$('web').querySelector('span').getClientRects().length && $('web').getAttribute('aria-label') === 'Web search');
    check('a gear opens the settings', $('settings').getAttribute('aria-label') === 'Settings' && $('settings').textContent.trim() === '' && $('settings').querySelector('use').getAttribute('href') === '#icon-gear');
    check('a new chat', $('send').disabled && page.querySelector('.empty') && $('effort').value === 'high');
    write('  ');
    check('nothing to send', $('send').disabled);

    write('A question');
    press('Enter', {isComposing: true});
    press('Enter', {shiftKey: true});
    check('Enter within a Chinese word, or with Shift, does not send', !all('article').length);
    await say('How do I read a file? /fast');
    const a = page.querySelector('.answer');
    check('the answer is shown', a.querySelector('h2')?.textContent === 'Reading a file line by line' && a.querySelectorAll('td').length === 6, a.innerHTML.slice(0, 200));
    check('the thinking is folded', !a.querySelector('details').open && /^Thought for /.test(a.querySelector('summary').textContent));
    a.querySelector('summary').click();
    await until('the thinking unfolds', () => a.querySelector('details strong')?.textContent === 'two');
    check('tokens are shown', $('used').textContent === '1.5k / 131k' && $('context').title.startsWith('Context: 1,545 of 131,072 tokens') && a.querySelector('.speed').textContent === 'Reading 1,100 tokens/s (1,100 tokens) \u00b7 Writing 69 tokens/s (345 tokens)' && a.querySelector('.speed').title.startsWith('The 100 tokens before'), a.querySelector('.foot').textContent);
    check('the chat has a name', page.querySelector('#chats .current .open').textContent === 'How do I read a file? /fast');

    await say('echo /fast');
    let q = sent();
    check('the whole chat is sent, thinking too', q.messages.length === 3 && q.messages[1].reasoning_content.startsWith('The user') && q.messages[1].content.startsWith('## Reading') && q.reasoning_effort === 'high' && q.stream && q.return_progress, JSON.stringify(q).slice(0, 300));

    // editing the first message drops everything after it
    named('Edit').click();
    check('editing', !$('editing').hidden && $('text').value === 'How do I read a file? /fast');
    $('keep').click();
    check('editing can be left', $('editing').hidden && $('text').value === '');
    named('Edit').click();
    $('effort').value = 'none';
    $('effort').dispatchEvent(new win.Event('change'));
    await say('echo instead /fast');
    q = sent();
    check('an edited message replaces what came after it', all('article').length === 2 && q.messages.length === 1 && q.messages[0].content === 'echo instead /fast' && q.reasoning_effort === 'none');

    // the style is a temperature; without one the server's own counts
    const style = value => {
        $('temperature').value = value;
        $('temperature').dispatchEvent(new win.Event('change'));
    };
    check('the default style sends no temperature', $('temperature').value === '' && !('temperature' in q), JSON.stringify(q).slice(0, 300));
    style('0.3');
    named('Edit').click();
    await say('echo precisely /fast');
    check('another style sends its temperature', sent().temperature === 0.3, sent().temperature);
    await load(win.location.hash);
    check('the style survives a reload', $('temperature').value === '0.3');
    style('');
    named('Edit').click();
    await say('echo instead /fast');
    check('back to the default style', !('temperature' in sent()));
    for (const width of [360, 500, 700, 1200]) { // the buttons below the message stay inside its frame
        frame.style.width = width + 'px';
        await sleep(50);
        for (const on of ['false', 'true']) { // with web search on, its button is wider
            $('web').setAttribute('aria-pressed', on);
            const row = all('.tools > :not([hidden])').map(e => e.getBoundingClientRect()).filter(r => r.width);
            const end = $('composer').getBoundingClientRect().right - 8, last = Math.max(...row.map(r => r.right)), line = Math.max(...row.map(r => r.top)) - Math.min(...row.map(r => r.top));
            check(`the buttons fit into one line of ${width} pixels, web search ${on === 'true' ? 'on' : 'off'}`, last <= end && line < 12, `${last} > ${end}, ${line}`);
        }
        $('web').setAttribute('aria-pressed', 'false');
    }
    named('Try again').click();
    await until('another answer', () => !idle());
    await until('the end of another answer', idle);
    check('trying again', all('article').length === 2);

    // stopping, and another chat in the meantime
    write('wait');
    press('Enter');
    await until('the answer begins', () => all('.answer').at(-1).textContent.includes('And so on.'));
    check('a busy chat', page.querySelector('#chats .busy') && !$('stop').hidden && $('send').hidden);
    $('new').click();
    await until('a new chat beside a busy one', () => page.querySelector('.empty') && $('stop').hidden);
    page.querySelector('#chats .open').click();
    await until('back to the busy one', () => !$('stop').hidden);
    const before = all('.answer').at(-1).textContent.length;
    await until('it went on', () => all('.answer').at(-1).textContent.length > before + 20);
    page.dispatchEvent(new win.KeyboardEvent('keydown', {key: 'Escape', bubbles: true}));
    await until('Escape stops', idle);
    await until('a stopped answer says so', () => all('.answer').at(-1).querySelector('.note')?.textContent === 'Stopped.');

    // reading a long text
    write('document');
    press('Enter');
    await until('progress of reading', () => /^Reading, [\d,]+ of 60,000 tokens/.test(all('.state').at(-1).textContent) && page.querySelector('.state progress').max === 60000);
    $('stop').click();
    await until('stopped while reading', idle);
    check('what was read counts, also after stopping', $('used').textContent === '60k / 131k', $('used').textContent);

    // what goes wrong
    await say('too long');
    check('too long', all('.problem').at(-1)?.textContent.includes('This chat has 140,000 tokens, and TriDrake was started with room for 131,072.'), all('.problem').at(-1)?.textContent);
    await sleep(100);
    check('the end is in sight', $('log').scrollHeight - $('log').scrollTop - $('log').clientHeight < 3 && $('end').hidden);
    await say('refuse');
    check('the server says no', all('.problem').at(-1)?.textContent === 'this is not a picture that Windows can read');
    await say('break');
    check('an answer that breaks off', all('.problem').at(-1)?.textContent === 'The answer broke off.' && all('.answer').at(-1).textContent.includes('Half an ans'));

    await use_long_chats();
    await use_search();

    // attachments and instructions
    $('settings').click();
    $('system').value = 'Be brief.';
    $('done').click();
    $('new').click();
    await until('a new chat', () => page.querySelector('.empty'));
    const canvas = Object.assign(document.createElement('canvas'), {width: 40, height: 30});
    canvas.getContext('2d').fillRect(0, 0, 9, 9);
    const png = await new Promise(r => canvas.toBlob(r));
    const drop = files => {
        const t = new win.DataTransfer();
        files.forEach(f => t.items.add(f));
        page.body.dispatchEvent(new win.DragEvent('drop', {dataTransfer: t, bubbles: true, cancelable: true}));
    };
    drop([new win.File([png], 'dot.png', {type: 'image/png'}), new win.File(['Zeile eins \u00e4'], 'notes.txt'), new win.File([new Uint8Array([80, 75, 0, 1])], 'data.bin')]);
    await until('attached', () => all('#attached li').length === 2);
    check('no text in other files', $('toast').textContent.includes('data.bin is not a text file'));
    await say('echo /fast');
    q = sent();
    const parts = q.messages[1]?.content;
    check('instructions, picture and file are sent', q.messages[0].content === 'Be brief.' && parts?.[0].image_url.url.startsWith('data:image/png;base64,') && parts[1].text === 'File notes.txt:\n\nZeile eins \u00e4\n\necho /fast', JSON.stringify(q.messages).slice(0, 400));

    await use_documents(drop);

    // after a reload everything is still there
    await load(win.location.hash);
    check('chats survive a reload', all('article').length === 2 && all('#chats li').length === 2 && page.querySelector('.shown img') && page.querySelector('.file').textContent.startsWith('notes.txt'), page.body.innerText.slice(0, 200));
    page.querySelector('#chats .current .remove').click();
    await until('deleted', () => all('#chats li').length === 1 && page.querySelector('.empty'));
    named('Undo', $('toast')).click();
    await until('brought back', () => all('#chats li').length === 2 && all('article').length === 2);
    $('settings').click();
    $('forget').click();
    check('deleting all asks first', all('#chats li').length === 2 && $('forget').textContent === 'Really delete all 2 chats?');
    $('forget').click();
    await until('all deleted', () => !all('#chats li').length && page.querySelector('.empty'));
    await load();
    check('they stay deleted', !all('#chats li').length);
}

// PDF and Word files, made by documents.py. They are read in the chat that is open, and nothing of them stays in it
async function use_documents(drop) {
    const sample = async name => new win.File([await (await fetch('/sample/' + name)).blob()], name);
    const chips = () => all('#attached .file').map(f => f.textContent);
    const settled = () => until('read', () => !all('#attached [aria-label^="Do not read"]').length && !$('closed-file').open, 20000);
    const read = async name => { // what is attached, and what the page says
        $('toast').querySelector('span').textContent = '';
        drop([await sample(name)]);
        await until('begun: ' + name, () => all('#attached li').length || $('toast').textContent.trim());
        await settled();
        return $('toast').querySelector('span').textContent;
    };
    const clear = () => all('#attached button').forEach(b => b.click());
    const sent_text = async () => { // what the model gets of the attached files
        const messages = all('article').length;
        await say('echo /fast');
        await until('answered', () => all('article').length === messages + 2 && $('stop').hidden && all('.answer').at(-1).querySelector('code'));
        return sent().messages.at(-1).content;
    };
    const chat = win.location.hash;
    $('new').click();
    await until('a new chat', () => page.querySelector('.empty'));

    let said = await read('two.pdf');
    check('a PDF file is attached', !said && chips().length === 1 && chips()[0].startsWith('two.pdf'), said + chips());
    let text = await sent_text();
    check('the text of a PDF file', text === 'File two.pdf:\n\n[Page 1]\nHello from page one,\nsecond line \u00e4.\n\n[Page 2]\nAnd page two.\n\necho /fast', JSON.stringify(text));
    const asian = await (await fetch('/sample/asian.json')).json();
    for (const name in asian) await read(name + '.pdf');
    await read('asian.docx');
    text = await sent_text();
    for (const [name, words] of Object.entries(asian)) check('a PDF file without its font: ' + name, text.includes(`File ${name}.pdf:\n\n[Page 1]\n${words}\n`), JSON.stringify(text));
    check('Asian text in a Word file', text.includes('File asian.docx:\n\n' + Object.values(asian).join('\n\n') + '\n'), JSON.stringify(text));
    await read('good.docx');
    text = await sent_text();
    const wanted = 'File good.docx:\n\n' + await (await fetch('/sample/good.txt')).text() + '\n\necho /fast';
    check('the text of a Word file', text === wanted, JSON.stringify(text));

    said = await read('partly.pdf');
    check('a page without text', said.includes('has one page without text') && chips().length === 1, said);
    clear();
    for (const [name, words] of [['scan.pdf', 'probably a scan'], ['broken.pdf', 'is damaged'], ['cut.docx', 'is damaged'], ['bomb.docx', 'has too much text'], ['entities.docx', 'is damaged'],
                                 ['table.xlsx', 'is an Excel file'], ['other.zip', 'is not a text, PDF or Word file'], ['old.doc', 'Save it as .docx']]) {
        said = await read(name);
        check('not attached: ' + name, said.startsWith(name + ' ') && said.includes(words) && !chips().length, said + chips());
    }

    // a password: a wrong one, the right one, none
    drop([await sample('locked.pdf')]);
    await until('asks for the password', () => $('closed-file').open);
    check('a password is asked for', $('closed-title').textContent === 'locked.pdf has a password' && $('wrong-password').hidden);
    $('password').value = 'nonsense';
    $('open-file').click();
    await until('asks again', () => $('closed-file').open && !$('wrong-password').hidden);
    $('password').value = 'open sesame';
    $('open-file').click();
    await until('opened', () => chips().length === 1 && !$('closed-file').open);
    await settled();
    text = await sent_text();
    check('a PDF file with a password', text.includes('[Page 1]\nA secret') && !$('password').value, JSON.stringify(text));
    drop([await sample('locked.pdf')]);
    await until('asks for the password', () => $('closed-file').open);
    $('leave-closed').click();
    await settled();
    check('without the password', !chips().length && $('toast').textContent.includes('it needs its password'), $('toast').textContent);

    // while a long one is being read: it says how far it is, nothing is sent, and it can be stopped
    $('text').value = 'draft';
    $('text').dispatchEvent(new win.Event('input'));
    drop([await sample('long.pdf')]);
    await until('says how far it is', () => /Reading page \d+ of 3000/.test(chips()[0]));
    const messages = all('article').length;
    $('composer').requestSubmit();
    check('nothing is sent while a file is being read', $('send').disabled && all('article').length === messages && $('toast').textContent.includes('is still being read'), $('toast').textContent);
    clear();
    await settled();
    await sleep(100);
    check('reading can be stopped', !chips().length && $('text').value === 'draft' && !$('send').disabled, chips());
    $('text').value = '';
    $('text').dispatchEvent(new win.Event('input'));

    page.querySelector('#chats .current .remove').click();
    await until('deleted', () => page.querySelector('.empty'));
    win.location.hash = chat;
    await until('back in the chat', () => all('article').length === 2);
}

document.body.append(frame);
try {
    await Promise.race([use_page(), sleep(75000).then(() => { throw new Error('too slow; the last check was: ' + lines.at(-1)); })]);
} catch (e) {
    check('the tests run to the end', false, e.stack);
}
lines.push(`${lines.length} checks, ${failed} failed`);
document.body.append(Object.assign(document.createElement('pre'), {textContent: lines.join('\n')}));
await fetch('/result', {method: 'POST', body: JSON.stringify({failed, lines})});
