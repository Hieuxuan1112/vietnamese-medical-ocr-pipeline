# 🏥 Vietnamese Medical OCR & Error Correction Pipeline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![AI Framework](https://img.shields.io/badge/PaddleOCR-ViT5-orange)
![Status](https://img.shields.io/badge/Status-Completed-green)

> **Hệ thống xử lý văn bản End-to-End: Tự động hóa quy trình OCR, sửa lỗi chính tả chuyên ngành Y học cổ truyền bằng Transformer (ViT5) và tóm tắt văn bản.**

## 🌟 Điểm nổi bật (Key Features)
* **OCR Robust Pipeline:** Tích hợp **PaddleOCR** với thuật toán tiền xử lý ảnh (Deskewing, Margin Cropping) để xử lý tài liệu scan chất lượng thấp.
* **AI Error Correction:** Fine-tune mô hình **ViT5 (Transformer)** đạt độ chính xác **94% Precision**, xử lý tốt lỗi dấu thanh và từ chuyên ngành (vd: *thục địa, đương quy*).
* **Automated Workflow:** Pipeline tự động phân loại PDF (Digital vs Scanned), làm sạch dữ liệu nhiễu và xuất kết quả đa định dạng (JSON, DOCX).

## 📊 Hiệu năng (Performance Metrics)
| Metric | Kết quả | Ghi chú |
| :--- | :--- | :--- |
| **OCR WER** | < 5% | Trên tài liệu scan tốt |
| **Correction Precision** | **94%** | ViT5 Fine-tuned (vượt trội so với Rule-based 92%) |
| **Processing Speed** | ~8.4s/page | Pipeline tuần tự đã tối ưu hóa |

## 🛠️ Cài đặt (Installation)
1. Clone dự án:
   ```bash
   git clone [https://github.com/Hieuxuan1112/vietnamese-medical-ocr-pipeline.git](https://github.com/Hieuxuan1112/vietnamese-medical-ocr-pipeline.git)