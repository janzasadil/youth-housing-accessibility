"""Self-contained PDF publication; analytical inputs are read without modification."""
import io
import json
import re
from html import escape
from pathlib import Path
import pymupdf as fitz
from . import __version__
from matplotlib import font_manager
from matplotlib.mathtext import math_to_image
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4, A3, landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, Frame, PageTemplate, Paragraph,
                               Spacer, Table, TableStyle, KeepTogether,
                               PageBreak, NextPageTemplate, Flowable)

CAPTIONS = [
    ("fig01_earnings_benchmark", "Earnings benchmark and rental requirements",
     "Panel A highlights wage-sector ages 20-29; comparators are muted. Spans are P10-P90 and P25-P75, with median points. Panel B shows A requirements at 30%/40% on the same earnings scale. Labels identify quantiles and endpoint values. Quantile ranges are not confidence intervals."),
    ("fig02_accessibility_curves", "Rental accessibility: A versus S60",
     "Light ribbons and distinct step edges are identification bounds; dotted curves interpolate only within observed support. Markers at 30%/40% are scenario-specific. Step breakpoints are calculated analytically with the same 1 CZK tolerance; the analytical grid is unchanged. A versus S75 is Supplement S1."),
    ("fig03_sharing_comparison", "The economics of shared housing",
     "Panel A marks the 20% S75 break-even discount. Panel B connects S75 and S60 savings: the segment is the extra expenditure from 7.5 m² more area per person. Panel C shows paired gain bounds at 40%; hollow endpoints and filled supported estimates have distinct shapes. The boxed Brno S60 endpoint identifies its +15 pp lower bound."),
    ("fig04_geographical_access", "Geographical variation in living-alone requirements",
     "A requirements at 40%: points are city spatial medians and segments the unweighted within-city IQR. These describe spatial dispersion, not confidence or identification intervals. Vertical lines identify national P10/P25/P50 where in range. The multi-arrangement comparison is Supplement S2."),
    ("fig05_housing_frontiers", "Arithmetic floor-area frontiers",
     "Class 1, one occupant, zero extras, a 40% criterion and fixed category unit prices. Complete curves use the same 20-60 thousand CZK range. Direct labels and line styles identify cities. Markers show primary median earnings and implied areas. No feasible supply range is inferred. Fixed arrangements are Supplement S3."),
    ("fig06_robustness", "Cost sensitivity and distributional assumptions",
     "Upper heatmaps vary A area and extras, with common normalization and a shared colourbar; complete outlines mark 30 m²/zero extras. The separate lower plot holds costs fixed for A/S60/S75. Hollow endpoints are identification bounds; filled markers show supported linear interpolation and crosses log-earnings interpolation. Tails remain missing.")]

SOURCE_NOTE = ("Sources: MF November 2025 v02 (September reference; pooled listings), ISPV annual 2025. "
               "City rents are unweighted category medians on common cadastral support. "
               "Primary earnings: national wage-sector ages 20-29, standard-profile modelled net. "
               "A: class 1, 30 m²/one payer; S60/S75: class 3, 60/75 m²/two equal payers. "
               "Zero extras unless varied. Bounds are not confidence intervals.")

SUPPLEMENT_CAPTIONS = [
    ("supp_fig02_a_s75","A versus S75 accessibility curves",
     "The same national earnings benchmark, reference rents and 1 CZK tolerance as Figure 2. Solid and dashed boundaries distinguish scenarios; dotted interpolation remains within quantile support."),
    ("supp_fig04_multi_arrangement","Geographical comparison of A and S75",
     "City spatial medians and within-city IQRs of required earnings at 40%. Symbols and colours distinguish arrangements. The IQRs describe spatial dispersion, not statistical or earnings-identification uncertainty."),
    ("supp_fig05_fixed_arrangements","Fixed housing arrangements",
     "Required individual net earnings at 40% for A, S75 and C. C is class 2, 50 m², two equal payers. Vertical guides mark primary P25/P50/P75 earnings. No joint-income distribution is inferred.")]


def typography(text):
    return text.replace("–", "-").replace("—", "-").replace("‑", "-")


def inline(text):
    text = escape(typography(text))
    text = text.replace("&lt;sub&gt;","<sub>").replace("&lt;/sub&gt;","</sub>")
    text = re.sub(r"\[([^]]+)\]\((https?://[^)]+)\)",
                  lambda m: '<link href="'+m[2]+'" color="#165575">'+m[1]+"</link>", text)
    text = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    return text


class VectorSlot(Flowable):
    def __init__(self, path, width, height, slots, clip=None):
        super().__init__()
        self.path, self.width, self.height, self.slots, self.clip = path, width, height, slots, clip

    def draw(self):
        x,y = self.canv.absolutePosition(0,0)
        page_height = self.canv._pagesize[1]
        self.slots.append((self.canv.getPageNumber()-1,
                           (x,page_height-y-self.height,x+self.width,page_height-y), self.path,self.clip))


def build_pdf(root, report):
    tmp = root/"tmp/pdfs"
    tmp.mkdir(parents=True,exist_ok=True)
    destination=root/"output/pdf/research_note.pdf"
    destination.parent.mkdir(parents=True,exist_ok=True)
    for label, family, weight, style in [("NoteSerif","DejaVu Serif","normal","normal"),
            ("NoteSerifBold","DejaVu Serif","bold","normal"),
            ("NoteSerifItalic","DejaVu Serif","normal","italic"),
            ("NoteSans","DejaVu Sans","normal","normal"),
            ("NoteSansBold","DejaVu Sans","bold","normal")]:
        path=font_manager.findfont(font_manager.FontProperties(family=family,weight=weight,style=style))
        pdfmetrics.registerFont(TTFont(label,path))
    pdfmetrics.registerFontFamily("NoteSerif",normal="NoteSerif",bold="NoteSerifBold",italic="NoteSerifItalic",boldItalic="NoteSerifBold")
    styles={
        "body": ParagraphStyle("body",fontName="NoteSerif",fontSize=10.4,leading=14.3,spaceAfter=7.5,alignment=TA_LEFT),
        "title": ParagraphStyle("title",fontName="NoteSansBold",fontSize=23,leading=27,spaceAfter=9),
        "subtitle": ParagraphStyle("subtitle",fontName="NoteSans",fontSize=13.2,leading=18,spaceAfter=12),
        "h3": ParagraphStyle("h3",fontName="NoteSansBold",fontSize=12,leading=16,spaceBefore=13,spaceAfter=7,keepWithNext=True),
        "h4": ParagraphStyle("h4",fontName="NoteSansBold",fontSize=10.6,leading=14,spaceBefore=8,spaceAfter=5,keepWithNext=True),
        "caption": ParagraphStyle("caption",fontName="NoteSans",fontSize=9,leading=12,spaceAfter=7,keepWithNext=True),
        "table": ParagraphStyle("table",fontName="NoteSans",fontSize=8.6,leading=11),
        "reference": ParagraphStyle("reference",fontName="NoteSerif",fontSize=9,leading=12,spaceAfter=8),
        "plate_title": ParagraphStyle("plate_title",fontName="NoteSansBold",fontSize=15,leading=19,spaceAfter=8),
        "plate_caption": ParagraphStyle("plate_caption",fontName="NoteSerif",fontSize=9.4,leading=13,spaceAfter=7),
    }
    slots=[]
    def footer(canvas,doc):
        width,height=canvas._pagesize
        canvas.setFont("NoteSans",8)
        canvas.setFillColor(colors.HexColor("#52616b"))
        canvas.drawString(43,23,"Entering the Rental Market | "+__version__)
        canvas.drawRightString(width-43,23,str(doc.page))
    templates=[]
    for name,size in [("text",A4),("landscape",landscape(A4)),("wide",landscape(A3))]:
        width,height=size
        templates.append(PageTemplate(id=name,pagesize=size,frames=[Frame(43,42,width-86,height-87,id=name,leftPadding=0,rightPadding=0,topPadding=0,bottomPadding=0)],onPage=footer))
    doc=BaseDocTemplate(str(tmp/"text.pdf"),pagesize=A4,pageTemplates=templates,
        title="Entering the Rental Market",author="",subject="2025 Czech rental-entry benchmark study, version 1.0.1",invariant=1)
    story=[]
    blocks=re.split(r"\n\s*\n",report.strip())
    table_count=0
    references=False
    for block in blocks:
        block=block.strip()
        if not block:continue
        if block.startswith("![Figure "):
            continue  # Six numbered vector plates follow the self-contained text and references.
        if block.startswith("$$"):
            formula=block.strip("$").strip()
            path=tmp/f"equation_{len(slots)}_{len(story)}.pdf"
            math_to_image("$"+formula+"$",str(path),format="pdf",dpi=300,
                          prop=font_manager.FontProperties(size=12))
            with fitz.open(path) as eq:
                rect=eq[0].rect
            width=min(rect.width,A4[0]-100)
            height=rect.height*width/rect.width
            asset=VectorSlot(path,width,height,slots)
            asset.hAlign="CENTER"
            story.extend([Spacer(1,2),asset,Spacer(1,10)])
        elif block.startswith("|"):
            rows=[r.strip().strip("|").split("|") for r in block.splitlines()]
            rows=[r for r in rows if not all(re.fullmatch(r"\s*[-:]+\s*",c) for c in r)]
            widths=[[166,60,60,60,60,60],[132,34,76,79,80,65],[132,72,83,83,96]][table_count]
            table_count+=1
            cells=[[Paragraph(inline(c.strip()),styles["table"]) for c in r] for r in rows]
            table=Table(cells,colWidths=widths,repeatRows=1,hAlign="LEFT")
            table.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#eaf0f3")),
                ("LINEBELOW",(0,0),(-1,0),.7,colors.HexColor("#69818e")),
                ("LINEBELOW",(0,1),(-1,-1),.25,colors.HexColor("#d2dce0")),
                ("VALIGN",(0,0),(-1,-1),"TOP"),("LEFTPADDING",(0,0),(-1,-1),5),
                ("RIGHTPADDING",(0,0),(-1,-1),5),("TOPPADDING",(0,0),(-1,-1),5),
                ("BOTTOMPADDING",(0,0),(-1,-1),5)]))
            story.extend([table,Spacer(1,10)])
        elif block.startswith("#"):
            n=len(block)-len(block.lstrip("#"))
            title=block.lstrip("# ")
            if title=="References":
                references=True
                story.append(PageBreak())
            key={1:"title",2:"subtitle",3:"h3",4:"h4"}.get(n,"h4")
            story.append(Paragraph(inline(title),styles[key]))
        else:
            key="reference" if references else "caption" if re.match(r"^Table \d+\.",block) else "body"
            story.append(Paragraph(inline(block.replace("\n"," ")),styles[key]))
    layout=[]
    for i,(stem,title,caption) in enumerate(CAPTIONS+SUPPLEMENT_CAPTIONS,1):
        size=A4
        mode="text"
        width,height=size
        story.extend([NextPageTemplate(mode),PageBreak()])
        folder="publication" if i<=6 else "supplementary"
        path=root/f"results/figures/{folder}/{stem}.pdf"
        with fitz.open(path) as figure:
            page=figure[0]
            clip=page.rect
        available_width=width-86
        caption_p=Paragraph(inline(caption),styles["plate_caption"])
        source_p=Paragraph(inline(SOURCE_NOTE),styles["plate_caption"])
        caption_height=caption_p.wrap(available_width,1000)[1]+source_p.wrap(available_width,1000)[1]+28
        scale=min(1.,available_width/clip.width,(height-87-caption_height)/clip.height)
        asset=VectorSlot(path,clip.width*scale,clip.height*scale,slots,tuple(clip))
        asset.hAlign="CENTER"
        # Source title remains in the vector plate; caption supplies the numbered reference.
        label=f"Figure {i}" if i<=6 else f"Supplement S{i-6}"
        story.extend([asset,Spacer(1,8),Paragraph(f"<b>{label}. {escape(title)}.</b> "+inline(caption),styles["plate_caption"]),source_p])
        layout.append(dict(figure=label,page_size=list(size),vector_scale=scale,clip=list(clip),caption_font_pt=9.4))
    doc.build(story)
    final=fitz.open(tmp/"text.pdf")
    for page_number,rect,path,clip in slots:
        with fitz.open(path) as source:
            final[page_number].show_pdf_page(fitz.Rect(rect),source,0,clip=fitz.Rect(clip) if clip else None)
    final.set_metadata({"title":"Entering the Rental Market: Distributional Accessibility of Independent Housing for Young Employees in Czechia",
                        "subject":"Empirical research note, version 1.0.1", "producer":"youth-housing-cz 1.0.1"})
    final.save(destination,garbage=4,deflate=True,no_new_id=True)
    page_count=len(final)
    final.close()
    (root/"audit/pdf_layout.json").write_text(json.dumps(dict(pages=page_count,embedded_vector_figures=6,supplementary_figures=3,embedded_equations=len(slots)-9,figure_layout=layout),indent=2),encoding="utf-8")
    print(f"Built self-contained PDF: {page_count} pages, six publication figures and three supplements")
