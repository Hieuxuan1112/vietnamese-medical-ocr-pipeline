import os
import cv2
import fitz
import json
import numpy as np
import logging
import unicodedata
import re
from pathlib import Path
from typing import List, Dict
from PIL import Image
from tqdm import tqdm
from docx import Document
from docx.shared import Pt
from docx.oxml.ns import qn

# ---- Setup Environment ----
os.environ["FLAGS_use_mkldnn"] = "0"
os.environ["FLAGS_enable_mkldnn"] = "0"
os.environ["DISABLE_MODEL_SOURCE_CHECK"] = "True"

try:
    from paddleocr import PaddleOCR
except ImportError:
    raise ImportError("Thiếu thư viện! Hãy chạy: pip install paddlepaddle paddleocr")

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

# ============================================================
# CONFIG
# ============================================================
OUTPUT_FOLDER = "output"
RECONSTRUCTED_FOLDER = "reconstructed"  # Folder mới chứa PDF tái tạo
REOCR_FOLDER = "reocr_results"  # Kết quả OCR lại

os.makedirs(RECONSTRUCTED_FOLDER, exist_ok=True)
os.makedirs(REOCR_FOLDER, exist_ok=True)

# ============================================================
# TEXT PROCESSING UTILS (từ final.py)
# ============================================================
def text_normalize_uni(x: str) -> str:
    return unicodedata.normalize("NFC", x)

def clean_text_paragraphs(text: str) -> str:
    text = text_normalize_uni(text or "")
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    paras, buf = [], []
    for l in lines:
        buf.append(l)
        if l.endswith(".") or l.endswith(":") or l.endswith(";") or len(buf) >= 4: 
            paras.append(" ".join(buf))
            buf = []
    if buf: paras.append(" ".join(buf))
    return "\n\n".join(paras)

def common_language_fix(text: str) -> str:
    """Sửa lỗi chính tả OCR đặc thù cho Sách Y Học Cổ Truyền"""
    replacements = [
        (r"\bCong dung\b", "Công dụng"), (r"\bbénh\b", "bệnh"),
        (r"\bthuoc\b", "thuốc"), (r"\bduoc\b", "được"),
        (r"\bkhong\b", "không"), (r"\bnguoi\b", "người"),
        (r"\bDong y\b", "Đông y"), (r"\bHuyet ap\b", "Huyết áp"),
        (r"\bcao huyet ap\b", "cao huyết áp"), (r"\bö\b", "ơ"), (r"\bü\b", "ư"),
        (r"l00", "100"), (r"l0", "10"), (r"l2", "12"), (r"\bO\b", "0"),
    ]
    
    med_replacements = [
        (r"\bCan khuong\b", "Can khương"), (r"\bSinh khuong\b", "Sinh khương"),
        (r"\bThuc dia\b", "Thục địa"), (r"\bBach thuoc\b", "Bạch thược"),
        (r"\bCam thao\b", "Cam thảo"), (r"\bDuong quy\b", "Đương quy"),
        (r"\bDang sam\b", "Đẳng sâm"), (r"\bHoai san\b", "Hoài sơn"),
    ]
    
    for pat, rep in replacements + med_replacements:
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    return text

def vietnamese_nlp_fix(text: str) -> str:
    try: text = text_normalize_uni(text)
    except: pass
    
    replacements = {
        r"\bva\b": "và", r"\bneu\b": "nếu",
        r"\bmi ngay\b": "mỗi ngày", r"\bdé\b": "để",
        r"\s+": " "
    }
    for pat, rep in replacements.items():
        text = re.sub(pat, rep, text, flags=re.IGNORECASE)
    
    text = re.sub(r"[^\w\sÀ-Ỹà-ỹ\.,;\(\)\-:/%0-9]", " ", text)
    return text.strip()

# ============================================================
# OCR INIT
# ============================================================
def init_ocr() -> PaddleOCR:
    logging.getLogger('ppocr').setLevel(logging.ERROR)
    return PaddleOCR(
        lang="vi",
        use_textline_orientation=True,
        text_det_limit_side_len=960
    )

# ============================================================
# IMAGE ENHANCEMENT
# ============================================================
def enhance_image_for_ocr(img: np.ndarray) -> np.ndarray:
    """Tăng cường chất lượng ảnh trước OCR"""
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    
    # Denoise
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    
    # Adaptive threshold
    binary = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
        cv2.THRESH_BINARY, 11, 2
    )
    
    # Morphological cleaning
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    
    return cleaned

def sort_images_naturally(image_list: List[str]) -> List[str]:
    """Sắp xếp ảnh theo thứ tự tự nhiên"""
    def natural_key(text):
        return [int(c) if c.isdigit() else c.lower() for c in re.split('([0-9]+)', text)]
    return sorted(image_list, key=natural_key)

# ============================================================
# MAIN WORKFLOW CLASSES
# ============================================================
class ImagesToPDFReconstructor:
    """Tái tạo PDF từ images trong output/*/images/"""
    
    def __init__(self, output_folder: str, reconstructed_folder: str):
        self.output_folder = output_folder
        self.reconstructed_folder = reconstructed_folder
    
    def find_book_folders(self) -> List[str]:
        """Tìm tất cả các folder sách trong output/"""
        book_folders = []
        for item in os.listdir(self.output_folder):
            item_path = os.path.join(self.output_folder, item)
            if os.path.isdir(item_path) and item not in ['reconstructed', 'reocr_results']:
                images_dir = os.path.join(item_path, 'images')
                if os.path.exists(images_dir):
                    book_folders.append(item)
        return book_folders
    
    def get_images_from_folder(self, book_name: str) -> List[str]:
        """Lấy tất cả ảnh từ folder images của một sách"""
        images_dir = os.path.join(self.output_folder, book_name, 'images')
        if not os.path.exists(images_dir):
            return []
        
        extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif')
        image_files = []
        
        for file in os.listdir(images_dir):
            if file.lower().endswith(extensions):
                image_files.append(os.path.join(images_dir, file))
        
        return sort_images_naturally(image_files)
    
    def create_pdf_from_images(self, image_paths: List[str], output_pdf: str) -> bool:
        """Tạo PDF từ danh sách ảnh"""
        if not image_paths:
            logging.warning(f"Không có ảnh để tạo PDF: {output_pdf}")
            return False
        
        logging.info(f"Đang tạo PDF từ {len(image_paths)} ảnh...")
        
        try:
            # Mở ảnh đầu tiên
            first_img = Image.open(image_paths[0])
            pdf_pages = [first_img.convert('RGB')]
            
            # Thêm các ảnh còn lại
            for img_path in image_paths[1:]:
                img = Image.open(img_path).convert('RGB')
                pdf_pages.append(img)
            
            # Lưu PDF
            first_img.save(
                output_pdf, 
                save_all=True, 
                append_images=pdf_pages[1:],
                resolution=300.0,
                quality=95
            )
            
            logging.info(f"✅ Đã tạo PDF: {os.path.basename(output_pdf)}")
            return True
        except Exception as e:
            logging.error(f"❌ Lỗi tạo PDF {output_pdf}: {e}")
            return False
    
    def reconstruct_all(self) -> List[str]:
        """Tái tạo PDF cho tất cả các sách"""
        book_folders = self.find_book_folders()
        
        if not book_folders:
            logging.warning("Không tìm thấy folder nào có images trong output/")
            return []
        
        logging.info(f"Tìm thấy {len(book_folders)} sách cần tái tạo PDF")
        reconstructed_pdfs = []
        
        for book_name in book_folders:
            images = self.get_images_from_folder(book_name)
            
            if not images:
                logging.warning(f"Không có ảnh trong {book_name}/images/")
                continue
            
            output_pdf = os.path.join(self.reconstructed_folder, f"{book_name}_reconstructed.pdf")
            
            if self.create_pdf_from_images(images, output_pdf):
                reconstructed_pdfs.append(output_pdf)
        
        return reconstructed_pdfs

class EnhancedPDFReOCR:
    """OCR lại PDF với xử lý nâng cao và correction"""
    
    def __init__(self, ocr_engine: PaddleOCR, output_folder: str):
        self.ocr = ocr_engine
        self.output_folder = output_folder
    
    def ocr_page_enhanced(self, img: np.ndarray) -> Dict:
        """OCR một trang với enhancement và correction"""
        if img is None:
            return {"text": "", "text_corrected": "", "lines": []}
        
        # Enhance ảnh
        enhanced = enhance_image_for_ocr(img)
        
        # Convert về BGR
        if len(enhanced.shape) == 2:
            enhanced_bgr = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        else:
            enhanced_bgr = enhanced
        
        try:
            result = self.ocr.ocr(enhanced_bgr)
        except Exception as e:
            logging.error(f"Lỗi OCR: {e}")
            return {"text": "", "text_corrected": "", "lines": []}
        
        # Normalize result format (v2 vs v5)
        if not result:
            return {"text": "", "text_corrected": "", "lines": []}

        # PaddleOCR v5: result = [line, line, ...]
        # PaddleOCR v2: result = [[line, line, ...]]
        lines_raw = result[0] if isinstance(result[0], list) else result

        lines = []
        text_parts = []

        for line in lines_raw:
            if not isinstance(line, (list, tuple)) or len(line) < 2:
                continue

            bbox = line[0]
            info = line[1]

            text = ""
            conf = 0.0

            # PaddleOCR v5
            if isinstance(info, dict):
                text = info.get("text", "")
                conf = float(info.get("confidence", 0.0))

            # PaddleOCR cũ
            elif isinstance(info, (list, tuple)) and len(info) == 2:
                text, conf = info
                conf = float(conf)

            else:
                continue

            if text.strip() and conf > 0.5:
                lines.append({
                    "bbox": bbox,
                    "text": text,
                    "confidence": conf
                })
                text_parts.append(text)
                
        # Text gốc
        raw_text = "\n".join(text_parts)
        
        # Apply corrections
        corrected = clean_text_paragraphs(raw_text)
        corrected = common_language_fix(corrected)
        corrected = vietnamese_nlp_fix(corrected)
        
        return {
            "text": raw_text,
            "text_corrected": corrected,
            "lines": lines,
            
        }
    
    def process_pdf(self, pdf_path: str) -> Dict:
        """Xử lý một PDF"""
        pdf_name = Path(pdf_path).stem
        logging.info(f"▶ Đang OCR lại: {pdf_name}")
        
        doc = fitz.open(pdf_path)
        all_pages = []
        
        for page_idx in tqdm(range(len(doc)), desc=f"OCR {pdf_name}"):
            page = doc[page_idx]
            
            # Render với DPI cao
            pix = page.get_pixmap(dpi=400)
            img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            
            if pix.n == 4:
                img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
            elif pix.n == 1:
                img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
            
            # OCR với correction
            ocr_result = self.ocr_page_enhanced(img)
            
            all_pages.append({
                "page": page_idx + 1,
                "text_raw": ocr_result["text"],
                "text_corrected": ocr_result["text_corrected"],
                "lines": ocr_result["lines"]
            })
        
        doc.close()
        
        return {
            "pdf": pdf_name,
            "total_pages": len(all_pages),
            "pages": all_pages
        }
    
    def export_to_docx(self, results: Dict, output_path: str):
        """Xuất kết quả ra Word"""
        doc = Document()
        style = doc.styles["Normal"]
        style.font.name = "Times New Roman"
        style.font.size = Pt(13)
        rFonts = style._element.rPr.rFonts
        rFonts.set(qn("w:ascii"), "Times New Roman")
        rFonts.set(qn("w:eastAsia"), "Times New Roman")
        
        doc.add_heading(f"KẾT QUẢ OCR LẠI: {results['pdf']}", 0)
        doc.add_paragraph(f"Tổng số trang: {results['total_pages']}")
        doc.add_paragraph("="*60)
        
        for page in results["pages"]:
            doc.add_heading(f"Trang {page['page']}", 1)
            
            doc.add_heading("Text đã sửa lỗi:", 2)
            doc.add_paragraph(page["text_corrected"])
            
            doc.add_heading("Text gốc (OCR):", 2)
            doc.add_paragraph(page["text_raw"])
            doc.add_paragraph("-"*60)
        
        doc.save(output_path)
        logging.info(f"✅ Đã lưu DOCX: {os.path.basename(output_path)}")
    
    def save_results(self, results: Dict):
        """Lưu tất cả kết quả"""
        output_name = results['pdf']
        
        # 1. JSON đầy đủ
        json_path = os.path.join(self.output_folder, f"{output_name}_reocr.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        logging.info(f"✅ Đã lưu JSON: {os.path.basename(json_path)}")
        
        # 2. Text corrected
        txt_path = os.path.join(self.output_folder, f"{output_name}_corrected.txt")
        with open(txt_path, "w", encoding="utf-8") as f:
            for page in results["pages"]:
                f.write(f"{'='*60}\nTRANG {page['page']}\n{'='*60}\n")
                f.write(page["text_corrected"])
                f.write("\n\n")
        logging.info(f"✅ Đã lưu TXT: {os.path.basename(txt_path)}")
        
        # 3. Word document
        docx_path = os.path.join(self.output_folder, f"{output_name}_reocr.docx")
        self.export_to_docx(results, docx_path)
    
    def batch_process(self, pdf_paths: List[str]):
        """Xử lý nhiều PDF"""
        if not pdf_paths:
            logging.warning("Không có PDF nào để xử lý")
            return
        
        logging.info(f"Sẽ OCR lại {len(pdf_paths)} file PDF")
        
        for pdf_path in pdf_paths:
            try:
                results = self.process_pdf(pdf_path)
                self.save_results(results)
            except Exception as e:
                logging.error(f"❌ Lỗi xử lý {pdf_path}: {e}")

# ============================================================
# MAIN
# ============================================================
def main():
    print("="*80)
    print("CÔNG CỤ TÁI TẠO PDF VÀ OCR LẠI VỚI CORRECTION")
    print("Workflow: output/*/images/ → reconstructed/*.pdf → reocr_results/*")
    print("="*80)
    
    # BƯỚC 1: Tái tạo PDF từ images
    print("\n[BƯỚC 1] Đang tái tạo PDF từ images trong output/*/images/...")
    reconstructor = ImagesToPDFReconstructor(OUTPUT_FOLDER, RECONSTRUCTED_FOLDER)
    reconstructed_pdfs = reconstructor.reconstruct_all()
    
    if not reconstructed_pdfs:
        print("❌ Không có PDF nào được tạo. Kiểm tra lại folder output/")
        return
    
    print(f"✅ Đã tạo {len(reconstructed_pdfs)} file PDF")
    
    # BƯỚC 2: OCR lại với enhancement + correction
    print("\n[BƯỚC 2] Đang OCR lại với enhancement và correction...")
    ocr_engine = init_ocr()
    reocr_processor = EnhancedPDFReOCR(ocr_engine, REOCR_FOLDER)
    reocr_processor.batch_process(reconstructed_pdfs)
    
    print("\n" + "="*80)
    print("✅ HOÀN TẤT!")
    print(f"PDF tái tạo: {RECONSTRUCTED_FOLDER}/")
    print(f"Kết quả OCR: {REOCR_FOLDER}/")
    print("   - *_reocr.json (JSON đầy đủ với bbox + confidence)")
    print("   - *_corrected.txt (Text đã sửa lỗi)")
    print("   - *_reocr.docx (Word document so sánh raw vs corrected)")
    print("="*80)

if __name__ == "__main__":
    main()