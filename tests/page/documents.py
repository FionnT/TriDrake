"""PDF and Word files for the tests of the chat page, made here from nothing. Python's standard library is enough."""
import hashlib, io, struct, zipfile, zlib

PAD = bytes.fromhex('28BF4E5E4E758A4164004E56FFFA01082E2E00B6D0683E802F0CA9FE6453697A')


def rc4(key, data):
    s, j, out = list(range(256)), 0, bytearray()
    for i in range(256):
        j = (j + s[i] + key[i % len(key)]) % 256
        s[i], s[j] = s[j], s[i]
    i = j = 0
    for b in data:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        out.append(b ^ s[(s[i] + s[j]) % 256])
    return bytes(out)


def pdf(pages, font='<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>', password=''):
    """pages: for each one its lines as bytes; a page without lines is empty"""
    ident, lock, key = b'0123456789abcdef', '', None
    if password:  # the oldest kind, 40-bit RC4: enough to see that the page asks
        known = (password.encode() + PAD)[:32]
        owner = rc4(hashlib.md5(known).digest()[:5], known)
        key = hashlib.md5(known + owner + struct.pack('<i', -4) + ident).digest()[:5]
        lock = f'<< /Filter /Standard /V 1 /R 2 /O <{owner.hex()}> /U <{rc4(key, PAD).hex()}> /P -4 >>'
    objects = {1: b'<< /Type /Catalog /Pages 2 0 R >>', 3: font.encode()}
    kids = []
    for n, lines in enumerate(pages):
        page, content = 10 + 2 * n, 11 + 2 * n
        data = b'BT /F1 12 Tf 72 720 Td 16 TL ' + b' '.join(b'<' + t.hex().encode() + b"> Tj T*" for t in lines) + b' ET' if lines else b''
        data = zlib.compress(data)
        if key: data = rc4(hashlib.md5(key + struct.pack('<I', content)[:3] + b'\0\0').digest()[:10], data)
        objects[page] = f'<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {content} 0 R >>'.encode()
        objects[content] = f'<< /Length {len(data)} /Filter /FlateDecode >>\nstream\n'.encode() + data + b'\nendstream'
        kids.append(f'{page} 0 R')
    objects[2] = f'<< /Type /Pages /Count {len(kids)} /Kids [{" ".join(kids)}] >>'.encode()
    if lock: objects[4] = lock.encode()
    out, places = bytearray(b'%PDF-1.4\n'), {}
    for n, body in sorted(objects.items()):
        places[n] = len(out)
        out += f'{n} 0 obj\n'.encode() + body + b'\nendobj\n'
    table = len(out)
    out += b'xref\n0 1\n0000000000 65535 f \n'
    for n, at in sorted(places.items()): out += f'{n} 1\n{at:010} 00000 n \n'.encode()
    out += f'trailer\n<< /Size {max(places) + 1} /Root 1 0 R /ID [<{ident.hex()}> <{ident.hex()}>]{" /Encrypt 4 0 R" if lock else ""} >>\nstartxref\n{table}\n%%EOF\n'.encode()
    return bytes(out)


# Their text is in a code of its own, without a font and without a word on what the codes mean: that takes the tables of PDF.js
def asian(font, table, ordering):
    return (f'<< /Type /Font /Subtype /Type0 /BaseFont /{font} /Encoding /{table} /DescendantFonts [<< /Type /Font /Subtype /CIDFontType0 /BaseFont /{font} '
            f'/CIDSystemInfo << /Registry (Adobe) /Ordering ({ordering}) /Supplement 2 >> /DW 1000 /FontDescriptor << /Type /FontDescriptor /FontName /{font} /Flags 4 '
            '/FontBBox [0 -200 1000 900] /ItalicAngle 0 /Ascent 880 /Descent -120 /CapHeight 700 /StemV 90 >> >>] >>')


ASIAN = {  # name -> text, its code, font, table, characters
    'chinese': ('\u4f60\u597d\uff0c\u4e16\u754c', 'gbk', 'STSong-Light', 'GBK-EUC-H', 'GB1'),
    'chinese-unicode': ('\u4f60\u597d\uff0c\u4e16\u754c', 'utf-16-be', 'STSong-Light', 'UniGB-UCS2-H', 'GB1'),
    'traditional': ('\u81fa\u7063\u7e41\u9ad4\u4e2d\u6587', 'cp950', 'MSung-Light', 'ETen-B5-H', 'CNS1'),
    'japanese': ('\u6771\u4eac\u306e\u5929\u6c17\u306f\u30c6\u30b9\u30c8', 'cp932', 'HeiseiMin-W3', '90ms-RKSJ-H', 'Japan1'),
    'japanese-unicode': ('\u6771\u4eac\u306e\u5929\u6c17\u306f\u30c6\u30b9\u30c8', 'utf-16-be', 'HeiseiMin-W3', 'UniJIS-UTF16-H', 'Japan1'),
    'japanese-vertical': ('\u7e26\u66f8\u304d\u306e\u6587', 'cp932', 'HeiseiMin-W3', '90ms-RKSJ-V', 'Japan1'),
    'korean': ('\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4', 'cp949', 'HYSMyeongJo-Medium', 'KSCms-UHC-H', 'Korea1'),
}

W = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main" xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math" xmlns:mc="http://schemas.openxmlformats.org/markup-compatibility/2006"'
HEAD = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'


def archive(parts):
    b = io.BytesIO()
    with zipfile.ZipFile(b, 'w', zipfile.ZIP_DEFLATED) as z:
        for name, text in parts.items(): z.writestr(name, text)
    return b.getvalue()


def word(body, main='word/document.xml', **others):
    links = f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="r1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="{main}"/></Relationships>'
    return archive({'_rels/.rels': HEAD + links, main: HEAD + f'<w:document {W}><w:body>{body}<w:sectPr/></w:body></w:document>',
                    **{f'word/{n}.xml': HEAD + f'<w:{n} {W}>{x}</w:{n}>' for n, x in others.items()}})


def p(text, form=''): return f'<w:p>{f"<w:pPr>{form}</w:pPr>" if form else ""}{text if text.startswith("<") else r(text)}</w:p>'
def r(text, form=''): return f'<w:r>{f"<w:rPr>{form}</w:rPr>" if form else ""}<w:t xml:space="preserve">{text}</w:t></w:r>'
def style(name): return f'<w:pStyle w:val="{name}"/>'
def item(number, level=0): return f'<w:numPr><w:ilvl w:val="{level}"/><w:numId w:val="{number}"/></w:numPr>'
def cell(text, wide=1): return f'<w:tc><w:tcPr><w:gridSpan w:val="{wide}"/></w:tcPr>{p(text)}</w:tc>'
def level(n, form, text): return f'<w:lvl w:ilvl="{n}"><w:start w:val="1"/><w:numFmt w:val="{form}"/><w:lvlText w:val="{text}"/></w:lvl>'


STYLES = ('<w:style w:type="paragraph" w:default="1" w:styleId="Standard"><w:name w:val="Normal"/></w:style>'
          '<w:style w:type="paragraph" w:styleId="berschrift1"><w:name w:val="heading 1"/><w:basedOn w:val="Standard"/></w:style>'
          '<w:style w:type="paragraph" w:styleId="Meine"><w:name w:val="My heading"/><w:basedOn w:val="berschrift1"/></w:style>'
          f'<w:style w:type="paragraph" w:styleId="Punkt"><w:name w:val="List Bullet"/><w:pPr>{item(1)}</w:pPr></w:style>')
NUMBERING = ('<w:abstractNum w:abstractNumId="0">' + level(0, 'bullet', '\uf0b7') + level(1, 'bullet', 'o') + '</w:abstractNum>'
             '<w:abstractNum w:abstractNumId="1">' + level(0, 'decimal', '%1.') + level(1, 'lowerLetter', '%1.%2)') + '</w:abstractNum>'
             '<w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num><w:num w:numId="2"><w:abstractNumId w:val="1"/></w:num>'
             '<w:num w:numId="3"><w:abstractNumId w:val="1"/><w:lvlOverride w:ilvl="0"><w:startOverride w:val="5"/></w:lvlOverride></w:num>')
BOX = '<w:r><mc:AlternateContent><mc:Choice Requires="wps"><w:drawing><w:txbxContent>' + p('In a box') + '</w:txbxContent></w:drawing></mc:Choice><mc:Fallback><w:pict><w:txbxContent>' + p('In a box') + '</w:txbxContent></w:pict></mc:Fallback></mc:AlternateContent></w:r>'
BODY = ''.join([
    p('Report', style('berschrift1')), p('Details', style('Meine')),
    p(r('Costs &amp; ') + '<w:del><w:r><w:delText>old</w:delText><w:t>gone</w:t></w:r></w:del><w:ins>' + r('new') + '</w:ins>' + r('hidden', '<w:vanish/>') + r('.') + '<w:r><w:footnoteReference w:id="7"/></w:r>'),
    p('One', style('Punkt')), p('Two', item(1, 1)),
    p('First', item(2)), p('Below', item(2, 1)), p('Next', item(2, 1)), p('Second', item(2)), p('Again', item(2, 1)), p('Fifth', item(3)),
    '<w:tbl><w:tr>' + cell('Name') + cell('Price | net') + cell('Tax') + '</w:tr><w:tr>' + cell('Milk') + cell('1.20', 2) + '</w:tr></w:tbl>',
    p(r('Line') + '<w:r><w:br/></w:r>' + r('feed') + '<w:r><w:tab/></w:r>' + r('and tab') + BOX),
    p('<m:oMath><m:f><m:num><m:r><m:t>a</m:t></m:r></m:num><m:den><m:r><m:t>b</m:t></m:r></m:den></m:f><m:sSup><m:e><m:r><m:t>c</m:t></m:r></m:e><m:sup><m:r><m:t>2</m:t></m:r></m:sup></m:sSup></m:oMath>'),
    '<w:tbl><w:tr><w:tc>' + p('Only a frame') + '</w:tc></w:tr></w:tbl>', '<w:sdt><w:sdtContent>' + p('\u4f60\u597d \u00e4\u00f6\u00fc') + '</w:sdtContent></w:sdt>'])
WORD_TEXT = '''# Report

# Details

Costs & new.[^1]

- One
  - Two
1. First
  1.a) Below
  1.b) Next
2. Second
  2.a) Again
5. Fifth

| Name | Price \\| net | Tax |
| --- | --- | --- |
| Milk | 1.20 |  |

Line
feed\tand tab

In a box

(a)/(b)c^(2)

Only a frame

\u4f60\u597d \u00e4\u00f6\u00fc

[^1]: Without tax'''

good = word(BODY, styles=STYLES, numbering=NUMBERING, footnotes='<w:footnote w:id="7">' + p('Without tax') + '</w:footnote>')
FILES = {
    'two.pdf': pdf([[b'Hello from page one,', b'second line \xe4.'], [b'And page two.']]),
    **{name + '.pdf': pdf([[text.encode(code)]], asian(*font)) for name, (text, code, *font) in ASIAN.items()},
    'asian.docx': word(''.join(p(text) for text, *_ in ASIAN.values())),
    'scan.pdf': pdf([[], []]),
    'partly.pdf': pdf([[b'Only here'], []]),
    'locked.pdf': pdf([[b'A secret']], password='open sesame'),
    'broken.pdf': b'%PDF-1.4\nnothing that makes sense',
    'long.pdf': pdf([[f'Page number {n}'.encode()] for n in range(3000)]),
    'good.docx': good,
    'cut.docx': good[:len(good) // 2],
    'bomb.docx': word(p('a' * 70_000_000)),
    'entities.docx': archive({'word/document.xml': '<!DOCTYPE d [<!ENTITY a "aaaaaaaaaa">]><d>&a;</d>'}),
    'table.xlsx': word('', main='xl/workbook.xml'),
    'other.zip': archive({'a.txt': 'text'}),
    'old.doc': bytes.fromhex('d0cf11e0a1b11ae1') + bytes(600),
}
