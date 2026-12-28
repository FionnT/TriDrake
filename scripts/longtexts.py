# Builds the long test texts from files already on this computer: documentation, and needle prompts with codes hidden at 10%, 50% and 90% depth.
# usage: python longtexts.py <llama.cpp folder> <out folder> [characters per token]
import sys
from pathlib import Path
src, out, cpt = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 3.6
out.mkdir(exist_ok=True)
def join(*files): return '\n\n'.join((src / f).read_text(encoding='utf8') for f in files)
docs = join('tools/server/README.md', 'docs/build.md', 'docs/speculative.md', 'docs/autoparser.md', 'docs/function-calling.md', 'docs/ops.md')
more = docs + '\n\n' + join('docs/backend/SYCL.md', 'docs/backend/OPENVINO.md', 'docs/multimodal/tts.md', 'tools/llama-bench/README.md', 'grammars/README.md', 'docs/multimodal/MobileVLM.md',
    'docs/development/parsing.md', 'docs/backend/CANN.md', 'tools/quantize/README.md', 'docs/backend/OPENCL.md', 'docs/development/HOWTO-add-model.md')
(out / 'docs.txt').write_text(docs, encoding='utf8', newline='\n')
(out / 'more.txt').write_text(more, encoding='utf8', newline='\n')
# for the longest two: the rest of the documentation, then source code. `more` comes first, so the shorter texts stay as they are
rest = sorted(f for f in src.rglob('*.md') if f.read_text(encoding='utf8', errors='replace') not in more) + sorted((src / 'src').glob('*.cpp'))
most = more + ''.join('\n\n' + f.read_text(encoding='utf8', errors='replace') for f in rest)
needles = [(.10, 'Halvorsen', '7306-KITE'), (.50, 'Medina', '1958-MOSS'), (.90, 'Okafor', '4421-DUNE')]
for name, tokens in (('needle8k', 7900), ('needle16k', 16000), ('needle32k', 32300), ('needle64k', 62300), ('needle128k', 119800), ('needle256k', 223000), ('needle512k', 455000)):
    body = most[:int((tokens - 150) * cpt)]; assert len(body) == int((tokens - 150) * cpt)
    for depth, who, code in reversed(needles):
        at = body.index('\n', int(len(body) * depth)); body = body[:at] + f'\n\nNote: the code of the {who} locker is {code}.\n\n' + body[at:]
    ask = 'Three notes about lockers are hidden in the documentation above. What are the codes of the Halvorsen, Medina and Okafor lockers? Answer with one line per locker.'
    (out / f'{name}.txt').write_text(f'<|im_start|>user\n{body}\n\n{ask}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n', encoding='utf8', newline='\n')
