// Markdown to page elements. The model writes the text, so nothing in it may act: it only ever becomes text inside the elements made here,
// never HTML. Pictures become links, because loading one could tell its server what the chat is about.

// ---- blocks. A tree is made of {tag, children, ...} and strings

const FENCE = /^ {0,3}(`{3,}|~{3,})[ \t]*([^`]*)$/;
const HEADING = /^ {0,3}(#{1,6})[ \t]+(.*?)[ \t]*#*[ \t]*$/;
const RULE = /^ {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$/;
const QUOTE = /^ {0,3}>[ \t]?/;
const ITEM = /^([ \t]*)([-*+]|\d{1,9}[.)])([ \t]+|$)/;
const TABLE_LINE = /^[ \t]*\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$/;
const MATH = [[/^[ \t]*\\\[/, /\\\][ \t]*$/], [/^[ \t]*\$\$/, /\$\$[ \t]*$/]];

const blank = line => !line.trim();
const indent = line => line.match(/^[ \t]*/)[0].replace(/\t/g, '    ').length;
const table_at = (lines, i) =>
    lines[i].includes('|') && i + 1 < lines.length && lines[i + 1].includes('-') && lines[i + 1].includes('|') && TABLE_LINE.test(lines[i + 1]);
const starts = (lines, i) =>
    FENCE.test(lines[i]) || HEADING.test(lines[i]) || RULE.test(lines[i]) || QUOTE.test(lines[i]) || table_at(lines, i) || MATH.some(m => m[0].test(lines[i]));

// The end of the block that begins at line i. Whoever draws a growing text need only draw the blocks that have changed.
function block_end(lines, i) {
    const n = lines.length, fence = lines[i].match(FENCE);
    let k = i + 1;
    if (fence) {
        const close = new RegExp('^ {0,3}' + fence[1][0] + '{' + fence[1].length + ',}[ \\t]*$');
        while (k < n && !close.test(lines[k])) ++k;
        return Math.min(n, k + 1);
    }
    const math = MATH.find(m => m[0].test(lines[i]));
    if (math) {
        if (math[1].test(lines[i].replace(math[0], ''))) return k;
        while (k < n && !math[1].test(lines[k])) ++k;
        return Math.min(n, k + 1);
    }
    if (RULE.test(lines[i]) || HEADING.test(lines[i])) return k;
    if (QUOTE.test(lines[i])) {
        while (k < n && !blank(lines[k]) && (QUOTE.test(lines[k]) || !(starts(lines, k) || ITEM.test(lines[k])))) ++k;
        return k;
    }
    if (table_at(lines, i)) {
        k = i + 2;
        while (k < n && !blank(lines[k]) && lines[k].includes('|')) ++k;
        return k;
    }
    const item = lines[i].match(ITEM);
    if (item) {
        const base = indent(lines[i]);
        for (; k < n; ++k) {
            if (blank(lines[k])) {
                let next = k;
                while (next < n && blank(lines[next])) ++next;
                if (next === n || !(indent(lines[next]) > base || (ITEM.test(lines[next]) && !RULE.test(lines[next])))) return k;
            } else if (indent(lines[k]) <= base && !ITEM.test(lines[k]) && (blank(lines[k - 1]) || starts(lines, k))) return k;
            else if (RULE.test(lines[k])) return k;
        }
        return k;
    }
    // a year at the start of a line is no list: within a paragraph only a point or a 1 begins one
    while (k < n && !blank(lines[k]) && !starts(lines, k) && !/^[ \t]*([-*+]|1[.)])[ \t]/.test(lines[k])) ++k;
    return k;
}

// the text cut into blocks
export function split(text) {
    const lines = text.replace(/\r\n?/g, '\n').split('\n'), blocks = [];
    for (let i = 0; i < lines.length;) {
        if (blank(lines[i])) {
            ++i;
            continue;
        }
        const end = block_end(lines, i);
        blocks.push(lines.slice(i, end).join('\n'));
        i = end;
    }
    return blocks;
}

const cells = line => {
    const all = [];
    let cell = '', code = false;
    for (let i = 0; i < line.length; ++i) {
        if (line[i] === '\\' && line[i + 1] === '|') {
            cell += '|';
            ++i;
        } else if (line[i] === '|' && !code) {
            all.push(cell.trim());
            cell = '';
        } else {
            if (line[i] === '`') code = !code;
            cell += line[i];
        }
    }
    all.push(cell.trim());
    if (all[0] === '') all.shift();
    if (all.length && all[all.length - 1] === '') all.pop();
    return all;
};

function table(lines) {
    const head = cells(lines[0]), sides = cells(lines[1]).map(c => (c.endsWith(':') ? (c.startsWith(':') ? 'center' : 'right') : ''));
    const row = (line, tag) => {
        const all = typeof line === 'string' ? cells(line) : line;
        return {tag: 'tr', children: head.map((_, i) => ({tag, side: sides[i], children: inline(all[i] ?? '')}))};
    };
    return {tag: 'table', children: [{tag: 'thead', children: [row(head, 'th')]}, {tag: 'tbody', children: lines.slice(2).map(l => row(l, 'td'))}]};
}

function list(lines) {
    const lists = [];
    let current = null, items = [], base = 0;
    const shift = (line, by) => { // takes up to `by` columns of white space away
        let k = 0, column = 0;
        while (k < line.length && column < by && (line[k] === ' ' || line[k] === '\t')) column += line[k++] === '\t' ? 4 : 1;
        return line.slice(k);
    };
    for (const line of lines) {
        const m = line.match(ITEM);
        if (m && (!current || indent(line) < base + 2)) {
            const ordered = /\d/.test(m[2]), kind = ordered ? m[2].slice(-1) : m[2];
            if (!current || current.kind !== kind) {
                current = {tag: ordered ? 'ol' : 'ul', kind, items: []};
                if (ordered && parseInt(m[2]) !== 1) current.start = parseInt(m[2]);
                lists.push(current);
            }
            base = indent(line);
            items = [line.slice(m[0].length)];
            current.items.push({lines: items, by: base + m[2].length + Math.min(m[3].length || 1, 4)});
        } else
            items.push(shift(line, current.items[current.items.length - 1].by));
    }
    for (const l of lists)
        l.children = l.items.map(({lines}) => {
            const task = lines[0].match(/^\[([ xX])\][ \t]+/);
            if (task) lines[0] = lines[0].slice(task[0].length);
            const inside = parse(lines.join('\n'));
            // a single paragraph, or one followed by a list, stands in the item without the distance of a paragraph
            const loose = inside.filter(b => b.tag === 'p').length > 1;
            const children = loose ? inside : inside.flatMap(b => (b.tag === 'p' ? b.children : [b]));
            return {tag: 'li', children: task ? [task[1] === ' ' ? '\u2610 ' : '\u2611 ', ...children] : children};
        });
    return lists;
}

// the elements of one block, usually one
export function parse_block(text) {
    const lines = text.split('\n'), first = lines[0];
    const fence = first.match(FENCE);
    if (fence) {
        const closed = lines.length > 1 && new RegExp('^ {0,3}' + fence[1][0] + '{' + fence[1].length + ',}[ \\t]*$').test(lines[lines.length - 1]);
        return [{tag: 'code-block', language: fence[2].trim().split(/\s/)[0], text: lines.slice(1, closed ? -1 : undefined).join('\n')}];
    }
    if (MATH.some(m => m[0].test(first))) return [{tag: 'math-block', text: text.trim().replace(/^(\\\[|\$\$)\s*/, '').replace(/\s*(\\\]|\$\$)$/, '')}];
    if (RULE.test(first)) return [{tag: 'hr', children: []}];
    const heading = first.match(HEADING);
    if (heading) return [{tag: 'h' + heading[1].length, children: inline(heading[2])}];
    if (QUOTE.test(first)) return [{tag: 'blockquote', children: parse(lines.map(l => l.replace(QUOTE, '')).join('\n'))}];
    if (table_at(lines, 0)) return [table(lines)];
    if (ITEM.test(first)) return list(lines);
    return [{tag: 'p', children: inline(lines.map(l => l.replace(/^[ \t]+/, '')).join('\n'))}];
}

export const parse = text => split(text).flatMap(parse_block);

// ---- inside a paragraph

const ENTITIES = {amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: '\u00a0'};
const word = c => c !== undefined && /[\p{L}\p{N}]/u.test(c);
const web = url => /^(https?:\/\/|mailto:)/i.test(url);
const link = (url, children) => ({tag: 'a', url, children});

// what may begin with this character: [expression, element or string made of the match; undefined = it was none]
const RULES = {
    '\\': [
        [/\\\(([\s\S]+?)\\\)/y, m => ({tag: 'math', text: m[1].trim()})],
        [/\\\[([\s\S]+?)\\\]/y, m => ({tag: 'math', text: m[1].trim()})],
        [/\\\n/y, () => ({tag: 'br'})],
        [/\\([!-/:-@[-`{-~])/y, m => m[1]],
    ],
    '`': [[/(`+)([\s\S]*?[^`])\1(?!`)/y, m => ({tag: 'code', children: [m[2].replace(/\n/g, ' ').replace(/^ (.*[^ ].*) $/, '$1')]})], [/`+/y, m => m[0]]],
    '$': [
        [/\$\$([\s\S]+?)\$\$/y, m => ({tag: 'math', text: m[1].trim()})],
        // "costs $5 and $6" is none: a digit follows the second sign, or a space comes before it
        [/\$(?![\s$])([^$\n]*?[^\s$\\])\$(?![\p{L}\p{N}])/uy, m => ({tag: 'math', text: m[1]})],
    ],
    '*': [
        [/\*\*\*(?=[^\s*])([\s\S]*?[^\s*])\*\*\*(?!\*)/y, m => ({tag: 'strong', children: [{tag: 'em', children: inline(m[1])}]})],
        [/\*\*(?=\S)([\s\S]*?\S)\*\*(?!\*)/y, m => ({tag: 'strong', children: inline(m[1])})],
        [/\*(?=[^\s*])([\s\S]*?[^\s*])\*(?!\*)/y, m => ({tag: 'em', children: inline(m[1])})],
        [/\*+/y, m => m[0]],
    ],
    '_': [
        [/__(?=\S)([\s\S]*?\S)__(?![\p{L}\p{N}_])/uy, (m, before) => (word(before) ? undefined : {tag: 'strong', children: inline(m[1])})],
        [/_(?=[^\s_])([\s\S]*?[^\s_])_(?![\p{L}\p{N}_])/uy, (m, before) => (word(before) ? undefined : {tag: 'em', children: inline(m[1])})],
        [/_+/y, m => m[0]],
    ],
    '~': [[/~~(?=\S)([\s\S]*?\S)~~/y, m => ({tag: 'del', children: inline(m[1])})]],
    '!': [[/!\[([^\]]*)\]\(\s*<?([^\s)>]+)>?(?:\s+"[^"]*")?\s*\)/y, m => (web(m[2]) ? link(m[2], ['Picture: ' + (m[1] || m[2])]) : m[1] || m[0])]],
    '[': [
        [/\[((?:[^[\]]|\[[^[\]]*\])+)\]\(\s*<?((?:[^\s()<>]|\([^\s()]*\))*)>?(?:\s+"[^"]*")?\s*\)/y,
            m => (web(m[2]) ? link(m[2], inline(m[1])) : {tag: 'span', children: [...inline(m[1]), ...(m[2] ? [' (' + m[2] + ')'] : [])]})],
    ],
    '<': [[/<((?:https?:\/\/|mailto:)[^\s<>]+)>/iy, m => link(m[1], [m[1]])], [/<br\s*\/?>/iy, () => ({tag: 'br'})]],
    'h': [
        [/https?:\/\/[^\s<>"'`*|\\]+/iy,
            (m, before) => {
                if (word(before)) return undefined;
                let url = m[0].replace(/[.,;:!?]+$/, '');
                while (url.endsWith(')') && url.split('(').length < url.split(')').length) url = url.slice(0, -1);
                m.taken = url.length;
                return link(url, [url]);
            }],
    ],
    '&': [[/&(amp|lt|gt|quot|apos|nbsp);/y, m => ENTITIES[m[1]]]],
    '\n': [[/\n/y, () => ({tag: 'br'})]], // in a chat, a new line is meant as one
    ' ': [[/ +\n/y, () => ({tag: 'br'})]],
};
const NEXT = /[\\`$*_~![<h&\n ]/g;

export function inline(text) {
    const out = [];
    const say = s => {
        if (typeof s === 'string' && typeof out[out.length - 1] === 'string') out[out.length - 1] += s;
        else if (s !== '') out.push(s);
    };
    for (let i = 0; i < text.length;) {
        NEXT.lastIndex = i;
        const next = NEXT.exec(text);
        if (!next) {
            say(text.slice(i));
            break;
        }
        if (next.index > i) say(text.slice(i, next.index));
        i = next.index;
        let found = false;
        for (const [expression, make] of RULES[text[i]]) {
            expression.lastIndex = i;
            const m = expression.exec(text);
            const made = m && make(m, text[i - 1]);
            if (!m || made === undefined) continue;
            say(made);
            i += m.taken ?? m[0].length;
            found = true;
            break;
        }
        if (!found) say(text[i++]);
    }
    return out;
}

// ---- to the page

function element(node) {
    if (typeof node === 'string') return document.createTextNode(node);
    const make = (tag, name, ...children) => {
        const e = document.createElement(tag);
        if (name) e.className = name;
        e.append(...children);
        return e;
    };
    if (node.tag === 'code-block') {
        const copy = make('button', 'copy', 'Copy');
        copy.type = 'button';
        return make('figure', 'code', make('figcaption', '', make('span', '', node.language || 'text'), copy), make('pre', '', make('code', '', node.text)));
    }
    if (node.tag === 'math-block') return make('div', 'math', node.text);
    if (node.tag === 'math') return make('span', 'math', node.text);
    const e = make(node.tag, '', ...(node.children ?? []).map(element));
    if (node.tag === 'a') {
        e.href = node.url;
        e.target = '_blank';
        e.rel = 'noopener noreferrer';
        e.title = node.url;
    }
    if (node.start !== undefined) e.start = node.start;
    if (node.side) e.className = node.side;
    return node.tag === 'table' ? make('div', 'table', e) : e;
}

// Shows the text in this element. While a text grows, only its last block changes, and only that is drawn again.
export function render(into, text) {
    const blocks = split(text);
    for (let i = 0; i < blocks.length; ++i) {
        const old = into.children[i];
        if (old?.source === blocks[i]) continue;
        const made = document.createElement('div');
        made.source = blocks[i];
        made.append(...parse_block(blocks[i]).map(element));
        if (old) old.replaceWith(made);
        else into.append(made);
    }
    while (into.children.length > blocks.length) into.lastElementChild.remove();
}
