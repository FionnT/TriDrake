// The text of PDF and Word files, read by the browser: nothing leaves the computer. PDF.js reads PDF files and is loaded with the first one;
// a Word file is a ZIP archive of XML, for which browsers have all that it takes.

export class Unreadable extends Error {} // its message goes on after the file's name: "... has no text"

const MOST_XML = 64e6;  // bytes of one unpacked part: a small file can unpack to an enormous one
const MOST_TEXT = 12e6; // characters, several times what the largest context holds

const starts = (bytes, text) => [...text].every((c, i) => bytes[i] === c.charCodeAt(0));

// 'pdf', 'zip', 'old' (Office's format before 2007, which is also that of files with a password) or nothing
export function kind_of(bytes) {
    if (starts(bytes, 'PK\x03\x04')) return 'zip';
    if (starts(bytes, '\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1')) return 'old';
    for (let i = 0; i < Math.min(1024, bytes.length - 4); ++i) // some programs write something before it
        if (bytes[i] === 37 && starts(bytes.subarray(i, i + 5), '%PDF-')) return 'pdf';
    return '';
}

// progress(text) says how far it is, password(wrong) asks for one and gives null if there is none; signal stops it. Returns {text, note}
export async function read_document(kind, bytes, {progress, password, signal}) {
    if (kind === 'pdf') return read_pdf(bytes, progress, password, signal);
    if (kind === 'old') throw new Unreadable('has a password or is in an old Office format. Save it as .docx without a password');
    return {text: await read_word(bytes), note: ''};
}

// ---- PDF

// Lines stretched to the full width often have a space after every Chinese or Japanese character, which would double their tokens. Such lines are closed up;
// single spaces, as between the columns of a table, stay. Korean puts spaces between words and is left alone.
const HAN = '[\\u3001-\\u30ff\\u3400-\\u4dbf\\u4e00-\\u9fff\\uf900-\\ufaff\\uff00-\\uffef]';
const APART = new RegExp(`(?<=${HAN}) (?=${HAN})`, 'g'), TOGETHER = new RegExp(`${HAN}(?=${HAN})`, 'g');
export function close_up(line) {
    const apart = line.match(APART)?.length ?? 0;
    return apart >= 3 && apart > (line.match(TOGETHER)?.length ?? 0) ? line.replace(APART, '') : line;
}

async function read_pdf(bytes, progress, password, signal) {
    let pdfjs;
    try {
        pdfjs = await import('/pdfjs/pdf.min.mjs');
    } catch {
        throw new Unreadable('cannot be read: this browser is too old for PDF files, or TriDrake has ended');
    }
    signal.throwIfAborted();
    pdfjs.GlobalWorkerOptions.workerSrc = '/pdfjs/pdf.worker.min.mjs';
    // only the text is wanted: no fonts, no pictures, no forms with programs in them
    const task = pdfjs.getDocument({data: bytes, cMapUrl: '/pdfjs/', cMapPacked: true, disableFontFace: true, useSystemFonts: false, useWasm: false, enableXfa: false, verbosity: 0});
    const stop = () => task.destroy();
    signal.addEventListener('abort', stop);
    let given_up = false;
    task.onPassword = async (again, reason) => {
        const p = await password(reason === pdfjs.PasswordResponses.INCORRECT_PASSWORD);
        if (p !== null) return again(p);
        given_up = true;
        task.destroy();
    };
    try {
        const pdf = await task.promise, parts = [];
        let empty = 0, length = 0;
        for (let n = 1; n <= pdf.numPages; ++n) {
            progress(`page ${n} of ${pdf.numPages}`);
            const page = await pdf.getPage(n), {items} = await page.getTextContent();
            const text = items.map(i => (i.str ?? '') + (i.hasEOL ? '\n' : '')).join('').replace(/[ \t]+$/gm, '').replace(/\n{3,}/g, '\n\n').trim().split('\n').map(close_up).join('\n');
            page.cleanup();
            signal.throwIfAborted();
            if (!text) ++empty;
            else parts.push(`[Page ${n}]\n${text}`);
            if ((length += text.length) > MOST_TEXT) throw new Unreadable('has too much text');
        }
        if (!parts.length) throw new Unreadable('has no text, only pictures: it is probably a scan. Attach pictures of the pages that matter');
        const text = parts.join('\n\n'), strange = text.match(/[\ue000-\uf8ff\ufffd\0-\x08\x0e-\x1f]/g)?.length ?? 0;
        if (strange > text.length / 5) return {text, note: 'does not say which letters its fonts show, so much of its text may be nonsense'};
        return {text, note: empty ? `has ${empty === 1 ? 'one page' : `${empty} pages`} without text, perhaps scanned: the model cannot see ${empty === 1 ? 'it' : 'them'}` : ''};
    } catch (e) {
        signal.throwIfAborted();
        if (given_up) throw new Unreadable('was not attached: it needs its password');
        if (e instanceof Unreadable) throw e;
        throw new Unreadable('cannot be read: the PDF file is damaged, or this browser is too old');
    } finally {
        signal.removeEventListener('abort', stop);
        task.destroy();
    }
}

// ---- ZIP

const damaged = () => new Unreadable('is damaged');

function parts_of(bytes) { // name -> where it is
    const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength), parts = new Map();
    let end = bytes.length - 22;
    while (end >= Math.max(0, bytes.length - 22 - 65535) && v.getUint32(end, true) !== 0x06054b50) --end;
    if (end < 0 || v.getUint32(end, true) !== 0x06054b50) throw damaged();
    for (let k = v.getUint16(end + 10, true), at = v.getUint32(end + 16, true); k > 0; --k) {
        if (v.getUint32(at, true) !== 0x02014b50) throw damaged();
        const name = v.getUint16(at + 28, true);
        parts.set(new TextDecoder().decode(bytes.subarray(at + 46, at + 46 + name)),
                  {method: v.getUint16(at + 10, true), size: v.getUint32(at + 20, true), at: v.getUint32(at + 42, true)});
        at += 46 + name + v.getUint16(at + 30, true) + v.getUint16(at + 32, true);
    }
    return parts;
}

async function unpack(bytes, part) {
    const v = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    if (v.getUint32(part.at, true) !== 0x04034b50) throw damaged();
    const from = part.at + 30 + v.getUint16(part.at + 26, true) + v.getUint16(part.at + 28, true), packed = bytes.subarray(from, from + part.size);
    if (part.method !== 0 && part.method !== 8) throw damaged();
    let stream = new Blob([packed]).stream();
    if (part.method) stream = stream.pipeThrough(new DecompressionStream('deflate-raw'));
    const reader = stream.getReader(), pieces = [];
    for (let size = 0; ;) {
        const {value, done} = await reader.read();
        if (done) return new Blob(pieces).arrayBuffer();
        if ((size += value.length) > MOST_XML) {
            reader.cancel().catch(() => {});
            throw new Unreadable('has too much text');
        }
        pieces.push(value);
    }
}

// ---- Word

async function read_word(bytes) {
    try {
        const parts = parts_of(bytes);
        const xml = async name => {
            if (!parts.has(name)) return null;
            const raw = await unpack(bytes, parts.get(name)), start = new Uint8Array(raw, 0, Math.min(2, raw.byteLength)).join();
            const text = new TextDecoder(start === '255,254' ? 'utf-16le' : start === '254,255' ? 'utf-16be' : 'utf-8').decode(raw);
            if (text.includes('<!DOCTYPE')) throw damaged(); // never in a Word file, and it could make a short text endless
            const d = new DOMParser().parseFromString(text, 'application/xml');
            if (d.getElementsByTagName('parsererror').length) throw damaged();
            return d.documentElement;
        };
        const links = await xml('_rels/.rels');
        const main = [...links?.children ?? []].find(r => r.getAttribute('Type')?.endsWith('/officeDocument'))?.getAttribute('Target')?.replace(/^\//, '') ?? 'word/document.xml';
        if (/^xl\//.test(main)) throw new Unreadable('is an Excel file, which TriDrake cannot read yet. Save the sheet as CSV');
        if (/^ppt\//.test(main)) throw new Unreadable('is a PowerPoint file, which TriDrake cannot read yet. Save it as PDF');
        const root = await xml(main), folder = main.slice(0, main.lastIndexOf('/') + 1);
        const body = root && child(root, 'body');
        if (!body) throw new Unreadable('is not a text, PDF or Word file');
        const [styles, numbering, footnotes, endnotes] = await Promise.all(['styles', 'numbering', 'footnotes', 'endnotes'].map(n => xml(folder + n + '.xml')));
        const text = new Word(styles, numbering, footnotes, endnotes).text(body);
        if (!text) throw new Unreadable('has no text');
        if (text.length > MOST_TEXT) throw new Unreadable('has too much text');
        return text;
    } catch (e) {
        throw e instanceof Unreadable ? e : damaged();
    }
}

// elements and attributes by their names without the prefix: files in the "strict" format have other namespaces
const child = (e, name) => [...e?.children ?? []].find(c => c.localName === name);
const attribute = (e, name) => [...e?.attributes ?? []].find(a => a.localName === name)?.value;
const value = (e, name) => attribute(child(e, name), 'val');
const is_on = (e, name) => child(e, name) !== undefined && !['0', 'false', 'off'].includes(value(e, name));

const letters = n => String.fromCharCode(97 + (n - 1) % 26).repeat(Math.floor((n - 1) / 26) + 1);
function roman(n) {
    let r = '';
    for (const [v, s] of [[1000, 'm'], [900, 'cm'], [500, 'd'], [400, 'cd'], [100, 'c'], [90, 'xc'], [50, 'l'], [40, 'xl'], [10, 'x'], [9, 'ix'], [5, 'v'], [4, 'iv'], [1, 'i']])
        for (; n >= v; n -= v) r += s;
    return r;
}
function count_as(format, n) {
    if (n < 1 || n > 3999) return String(n);
    switch (format) {
    case 'lowerLetter': return letters(n);
    case 'upperLetter': return letters(n).toUpperCase();
    case 'lowerRoman': return roman(n);
    case 'upperRoman': return roman(n).toUpperCase();
    default: return String(n);
    }
}

// Writes a Word document as Markdown: headings, lists with their numbers, tables and notes. Deleted and hidden text is left out.
class Word {
    constructor(styles, numbering, footnotes, endnotes) {
        this.styles = new Map([...styles?.children ?? []].filter(s => s.localName === 'style').map(s => [attribute(s, 'styleId'), s]));
        this.normal = [...this.styles.values()].find(s => attribute(s, 'type') === 'paragraph' && attribute(s, 'default') === '1');
        const kinds = new Map(); // abstractNumId -> its levels
        this.lists = new Map();  // numId -> {levels, counts}; lists of one kind go on counting together
        for (const a of numbering?.children ?? [])
            if (a.localName === 'abstractNum')
                kinds.set(attribute(a, 'abstractNumId'), {counts: [], levels: new Map([...a.children].filter(l => l.localName === 'lvl').map(l => [+attribute(l, 'ilvl'), l]))});
        for (const n of numbering?.children ?? [])
            if (n.localName === 'num') {
                const kind = kinds.get(value(n, 'abstractNumId'));
                if (!kind) continue;
                const starts = new Map([...n.children].filter(o => o.localName === 'lvlOverride' && child(o, 'startOverride')).map(o => [+attribute(o, 'ilvl'), +value(o, 'startOverride')]));
                this.lists.set(attribute(n, 'numId'), {levels: kind.levels, counts: starts.size ? [] : kind.counts, starts});
            }
        const notes = root => new Map([...root?.children ?? []].map(n => [attribute(n, 'id'), n]));
        this.notes = {footnoteReference: notes(footnotes), endnoteReference: notes(endnotes)};
        this.used = []; // the notes that the text refers to
    }

    text(body) {
        const parts = [join(this.blocks(body))];
        for (let i = 0; i < this.used.length; ++i) // a note can refer to another one
            parts.push(`[^${i + 1}]: ${join(this.blocks(this.used[i])).replace(/\s*\n\s*/g, ' ').trim()}`);
        return parts.join('\n\n').trim();
    }

    // the paragraphs and tables in e: [{text, list}]
    blocks(e) {
        const all = [];
        for (const c of e.children)
            switch (c.localName) {
            case 'p': all.push(...this.paragraph(c)); break;
            case 'tbl': all.push(...this.table(c)); break;
            case 'del': case 'moveFrom': case 'sectPr': case 'tcPr': case 'sdtPr': case 'Fallback': break;
            default: all.push(...this.blocks(c)); // around others: sdt, sdtContent, customXml, ins, AlternateContent
            }
        return all;
    }

    // the first that find gives for the paragraph itself, its style, or a style on which that one is based
    formatted(p, find) {
        let got = find(child(p, 'pPr'));
        let style = this.styles.get(value(child(p, 'pPr'), 'pStyle')) ?? this.normal;
        for (let k = 0; got === undefined && style && k < 20; ++k) {
            got = find(child(style, 'pPr'), style);
            style = this.styles.get(value(style, 'basedOn'));
        }
        return got;
    }

    paragraph(p) {
        const boxes = [], text = this.runs(p, boxes).replace(/[ \t]+$/gm, '').trim(), after = boxes.flatMap(b => this.blocks(b));
        if (!text) return after;
        const outline = this.formatted(p, (f, style) => {
            const name = value(style, 'name') ?? '';
            if (/^title$/i.test(name)) return 0;
            return /^heading [1-9]$/i.test(name) ? +name.at(-1) - 1 : value(f, 'outlineLvl');
        });
        const heading = outline !== undefined && +outline < 9 ? '#'.repeat(Math.min(6, +outline + 1)) + ' ' : '';
        const id = this.formatted(p, f => value(child(f, 'numPr'), 'numId')), level = +(this.formatted(p, f => value(child(f, 'numPr'), 'ilvl')) ?? 0);
        const mark = this.mark(id, level);
        if (heading) return [{text: heading + (mark === '-' ? '' : mark && mark + ' ') + text.replace(/\s*\n\s*/g, ' ')}, ...after];
        if (!mark) return [{text}, ...after];
        const indent = '  '.repeat(level);
        return [{text: indent + mark + ' ' + text.replace(/\n/g, '\n  ' + indent), list: true}, ...after];
    }

    mark(id, level) { // "-" or the number, as Word shows it
        const list = this.lists.get(id), l = list?.levels.get(level);
        if (!l) return '';
        const format = value(l, 'numFmt') ?? 'decimal', start = k => list.starts.get(k) ?? +(value(list.levels.get(k), 'start') ?? 1);
        if (format === 'bullet') return '-';
        list.counts[level] = (list.counts[level] ?? start(level) - 1) + 1;
        list.counts.length = level + 1; // the levels below begin again
        if (format === 'none') return '';
        return (value(l, 'lvlText') ?? `%${level + 1}.`).replace(/%([1-9])/g, (_, k) => count_as(value(list.levels.get(k - 1), 'numFmt'), list.counts[k - 1] ??= start(k - 1))).trim();
    }

    runs(e, boxes) {
        let s = '';
        for (const c of e.children)
            switch (c.localName) {
            case 't': s += c.textContent; break;
            case 'tab': s += '\t'; break;
            case 'br': case 'cr': s += '\n'; break;
            case 'noBreakHyphen': s += '-'; break;
            case 'r': if (!is_on(child(c, 'rPr'), 'vanish')) s += this.runs(c, boxes); break;
            case 'txbxContent': boxes.push(c); break; // a text box: after the paragraph
            case 'footnoteReference': case 'endnoteReference': {
                const note = this.notes[c.localName].get(attribute(c, 'id'));
                if (!note) break;
                if (!this.used.includes(note)) this.used.push(note);
                s += `[^${this.used.indexOf(note) + 1}]`;
                break;
            }
            // formulas
            case 'f': s += `(${this.runs(child(c, 'num') ?? c, boxes)})/(${this.runs(child(c, 'den') ?? c, boxes)})`; break;
            case 'sup': case 'sub': {
                const small = this.runs(c, boxes);
                if (small) s += (c.localName === 'sup' ? '^' : '_') + `(${small})`;
                break;
            }
            case 'rad': s += `\u221a(${this.runs(child(c, 'e') ?? c, boxes)})`; break;
            case 'pPr': case 'rPr': case 'del': case 'moveFrom': case 'Fallback': case 'rt': break; // Fallback repeats what stands before it
            default: s += this.runs(c, boxes);
            }
        return s;
    }

    table(t) {
        const inside = (e, name) => [...e.children].flatMap(c => (c.localName === name ? [c] : ['sdt', 'sdtContent', 'customXml', 'ins'].includes(c.localName) ? inside(c, name) : []));
        const rows = inside(t, 'tr').filter(r => !child(child(r, 'trPr'), 'del')).map(r => inside(r, 'tc').flatMap(c => {
            const wide = Math.min(64, +(value(child(c, 'tcPr'), 'gridSpan') ?? 1) || 1);
            return [this.blocks(c), ...Array(wide - 1).fill([])];
        }));
        const width = rows.reduce((n, r) => Math.max(n, r.length), 0);
        if (width < 2) return rows.flat(2); // only a frame around text
        const lines = rows.map(r => '| ' + Array.from({length: width}, (_, i) => join(r[i] ?? []).replace(/\s*\n\s*/g, ' ').replace(/\|/g, '\\|')).join(' | ') + ' |');
        lines.splice(1, 0, '|' + ' --- |'.repeat(width));
        return [{text: lines.join('\n')}];
    }
}

// blocks with an empty line between them, but not within a list
const join = blocks => blocks.map((b, i) => (i ? (b.list && blocks[i - 1].list ? '\n' : '\n\n') : '') + b.text).join('');
