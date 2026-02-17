
import os
import zipfile
import re
import xml.etree.ElementTree as ET

def extract_text_from_docx(file_path):
    try:
        with zipfile.ZipFile(file_path) as document:
            xml_content = document.read('word/document.xml')
        
        tree = ET.fromstring(xml_content)
        text = []
        for elem in tree.iter():
            if elem.tag.endswith('t'):
                if elem.text:
                    text.append(elem.text)
            elif elem.tag.endswith('p'):
                text.append('\n')
        return ''.join(text)
    except Exception as e:
        return f"Error reading {file_path}: {str(e)}"

def main():
    docs_dir = r"c:\kawasaki_prototype\Session documents"
    files = sorted([f for f in os.listdir(docs_dir) if f.endswith('.docx')])
    
    for filename in files:
        file_path = os.path.join(docs_dir, filename)
        print(f"\n--- Reading {filename} ---\n")
        content = extract_text_from_docx(file_path)
        import sys
        sys.stdout.buffer.write((content + "\n" + "="*50 + "\n").encode('utf-8'))

if __name__ == "__main__":
    main()
