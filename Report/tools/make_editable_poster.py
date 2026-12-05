"""Rebuild the PDF as native editable PowerPoint text and vector shapes.
Requires pymupdf and python-pptx.
"""
from pathlib import Path
from io import BytesIO
import re
import pymupdf as fitz
from pptx import Presentation
from pptx.util import Pt
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement

ROOT = Path(__file__).resolve().parents[1]
doc = fitz.open(ROOT / 'poster.pdf')
page = doc[0]
prs = Presentation()
prs.slide_width = Pt(page.rect.width)
prs.slide_height = Pt(page.rect.height)
slide = prs.slides.add_slide(prs.slide_layouts[6])
def el(tag, **attrs):
    n = OxmlElement('a:' + tag)
    for k,v in attrs.items(): n.set(k,str(v))
    return n
def color(parent, rgb, opacity=1):
    c=el('srgbClr', val=''.join(f'{max(0,min(255,round(x*255))):02X}' for x in rgb))
    if opacity<1: c.append(el('alpha',val=round(opacity*100000)))
    parent.append(c)
def point(p): return dict(x=round(p.x*12700),y=round(p.y*12700))
# Preserve the PDF's vector paths as native PowerPoint freeform objects.
for i,d in enumerate(page.get_drawings()):
    box=slide.shapes.add_shape(1,0,0,prs.slide_width,prs.slide_height)
    box.name=f'Graphic {i+1}'
    for child in list(box._element):
        if child.tag.split('}')[-1]=='style': box._element.remove(child)
    sp=box._element.spPr
    for c in list(sp):
        if c.tag.split('}')[-1]!='xfrm': sp.remove(c)
    geom=el('custGeom')
    for tag in ['avLst','gdLst','ahLst','cxnLst']:geom.append(el(tag))
    geom.append(el('rect',l='0',t='0',r='r',b='b'))
    paths=el('pathLst')
    path=el('path',w=prs.slide_width,h=prs.slide_height,fill='norm' if d.get('fill') else 'none',stroke='1' if d.get('color') else '0')
    last=None
    def move(p):
        n=el('moveTo');n.append(el('pt',**point(p)));path.append(n)
    for item in d['items']:
        kind=item[0]
        if kind=='re':
            r=item[1];pts=[r.tl,r.tr,r.br,r.bl] if item[2]>0 else [r.tl,r.bl,r.br,r.tr]
            move(pts[0])
            for p in pts[1:]:
                n=el('lnTo');n.append(el('pt',**point(p)));path.append(n)
            path.append(el('close'));last=None
        elif kind in ('l','c'):
            if last is None or abs(last-item[1])>.001:move(item[1])
            n=el('lnTo' if kind=='l' else 'cubicBezTo')
            for p in item[2:]:n.append(el('pt',**point(p)))
            path.append(n);last=item[-1]
        else:raise ValueError(kind)
    if d.get('closePath'):path.append(el('close'))
    paths.append(path);geom.append(paths);sp.append(geom)
    if d.get('fill'):
        fill=el('solidFill');color(fill,d['fill'],d.get('fill_opacity',1));sp.append(fill)
    else:sp.append(el('noFill'))
    ln=el('ln',w=max(1,round((d.get('width') or 0)*12700)))
    if d.get('color'):
        fill=el('solidFill');color(fill,d['color'],d.get('stroke_opacity') or 1);ln.append(fill)
        if d.get('dashes') and d['dashes']!='[] 0':ln.append(el('prstDash',val='dash'))
    else:ln.append(el('noFill'))
    sp.append(ln)
# Raster photographs remain independently movable / replaceable pictures.
for b in page.get_text('dict')['blocks']:
    if b['type']==1:
        x0,y0,x1,y1=b['bbox']
        pic=slide.shapes.add_picture(BytesIO(b['image']),Pt(x0),Pt(y0),Pt(x1-x0),Pt(y1-y0))
        pic.name='Qualitative example images'
# Each text line is an editable textbox, retaining inline emphasis and symbols.
bold_ids={4,5,8,9,10,11,13,14,16,17,19,20,21,22,25,26,27,28,29,34,35,36,37,39,40,43}
text_count=0
for b in page.get_text('dict')['blocks']:
    for line in b.get('lines',[]):
        spans=line['spans'];x0,y0,x1,y1=line['bbox']
        if not any(s['text'].strip() for s in spans):continue
        shape=slide.shapes.add_textbox(Pt(x0),Pt(y0),Pt(x1-x0+6),Pt(y1-y0+6))
        shape.name='Text: '+''.join(s['text'] for s in spans)[:90]
        tf=shape.text_frame;tf.clear();tf.word_wrap=False
        tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
        p=tf.paragraphs[0];p.space_before=Pt(0);p.space_after=Pt(0)
        p.line_spacing=1.0
        for s in spans:
            run=p.add_run();run.text=s['text']
            font=run.font;font.size=Pt(s['size']);font.color.rgb=RGBColor.from_string(f"{s['color']:06X}")
            m=re.search(r'Type3 \((\d+)',s['font']);fid=int(m[1]) if m else 0
            font.name='Space Grotesk' if fid in {8,10,13,14} else 'Inter'
            font.bold=fid in bold_ids or 'Bold' in s['font']
            font.italic=bool(s['flags'] & 2)
        text_count+=1
out=ROOT/'poster.pptx'
prs.save(out)
check=Presentation(out)
assert len(check.slides)==1
assert sum(s.has_text_frame and bool(s.text) for s in check.slides[0].shapes)==text_count
print(f'Saved {out}: {text_count} editable text boxes, {len(page.get_drawings())} vector shapes, 1 picture.')
