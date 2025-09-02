import os
from docx2pdf import convert
from PyPDF2 import PdfReader, PdfWriter
from pdf2docx import Converter

def split_docx_by_pages(input_docx, split_size, output_dir="splits"):
    os.makedirs(output_dir, exist_ok=True)
    
    # Step 1: Convert DOCX → PDF
    pdf_file = os.path.join(output_dir, "temp.pdf")
    convert(input_docx, pdf_file)

    # Step 2: Read PDF and split into chunks
    reader = PdfReader(pdf_file)
    total_pages = len(reader.pages)
    part = 1
    
    for start in range(0, total_pages, split_size):
        end = min(start + split_size, total_pages)
        
        writer = PdfWriter()
        for i in range(start, end):
            writer.add_page(reader.pages[i])
        
        split_pdf = os.path.join(output_dir, f"part_{part}.pdf")
        with open(split_pdf, "wb") as f:
            writer.write(f)
        
        # Step 3: Convert split PDF back to DOCX
        split_docx = os.path.join(output_dir, f"part_{part}.docx")
        cv = Converter(split_pdf)
        cv.convert(split_docx, start=0, end=None)
        cv.close()
        
        print(f"Created {split_docx}")
        part += 1

    print("Splitting complete!")

# Example usage
split_docx_by_pages(R"C:\Users\Eashwar\Downloads\ZENfra_All_features - Copy.docx", split_size=14)
