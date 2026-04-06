"""Extract and display the structure of the CEG3001 Final Template."""
from docx import Document
from docx.shared import Pt, Cm, Inches, Emu
import sys

template_path = r"C:\Users\Admin\Downloads\CEG3001_Final_Template_v2520-1.0.docx"
doc = Document(template_path)

print("=" * 70)
print("TEMPLATE STRUCTURE")
print("=" * 70)

# Sections
for i, section in enumerate(doc.sections):
    print(f"\n--- Section {i} ---")
    print(f"  Page: {section.page_width} x {section.page_height} EMU")
    print(f"  Page inches: {section.page_width/914400:.1f} x {section.page_height/914400:.1f}")
    print(f"  Margins: L={section.left_margin/914400:.2f}in R={section.right_margin/914400:.2f}in "
          f"T={section.top_margin/914400:.2f}in B={section.bottom_margin/914400:.2f}in")

    # Headers
    try:
        header = section.header
        if header and not header.is_linked_to_previous:
            print(f"  Header paragraphs: {len(header.paragraphs)}")
            for p in header.paragraphs:
                print(f"    Header: style={p.style.name}, text={repr(p.text[:100])}")
                for run in p.runs:
                    print(f"      Run: bold={run.bold}, font={run.font.name}, size={run.font.size}")
    except:
        pass

    # Footers
    try:
        footer = section.footer
        if footer and not footer.is_linked_to_previous:
            print(f"  Footer paragraphs: {len(footer.paragraphs)}")
            for p in footer.paragraphs:
                print(f"    Footer: style={p.style.name}, text={repr(p.text[:100])}")
    except:
        pass

# Styles used
print("\n--- Styles Used ---")
styles_used = set()
for p in doc.paragraphs:
    if p.style:
        styles_used.add(p.style.name)
for s in sorted(styles_used):
    print(f"  {s}")

# All paragraphs
print("\n--- All Paragraphs ---")
for i, p in enumerate(doc.paragraphs):
    style = p.style.name if p.style else "None"
    alignment = str(p.alignment) if p.alignment else "None"
    text = p.text[:150] if p.text else ""

    # Check for images
    has_image = False
    for run in p.runs:
        if run._element.findall('.//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}drawing'):
            has_image = True

    extra = " [HAS IMAGE]" if has_image else ""
    print(f"[{i:3d}] {style:30s} | align={alignment:20s} | {repr(text)}{extra}")

# Tables
print("\n--- Tables ---")
for i, table in enumerate(doc.tables):
    print(f"\nTable {i}: {len(table.rows)} rows x {len(table.columns)} cols")
    for j, row in enumerate(table.rows):
        cells = [cell.text[:60] for cell in row.cells]
        print(f"  Row {j}: {cells}")

# Check for images in document
print("\n--- Images/Media ---")
for rel in doc.part.rels.values():
    if "image" in rel.reltype:
        print(f"  Image: {rel.target_ref}")

print("\n" + "=" * 70)
print("Done. Copy this output and share with Claude.")
