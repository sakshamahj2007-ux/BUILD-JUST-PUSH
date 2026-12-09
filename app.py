import os
import re
from io import BytesIO

import fitz  # PyMuPDF
import pytesseract
from PIL import Image, ImageEnhance, ImageFilter, ImageOps, UnidentifiedImageError
from flask import Flask, jsonify, render_template, request, send_file
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024  # 10 MB

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg", "webp"}
MAX_PDF_PAGES = 50
MAX_SIMPLIFY_CHARS = 100_000

# On Render, Tesseract is normally available at its default Linux path.
# Set TESSERACT_CMD only if your executable is installed somewhere else.
tesseract_path = os.environ.get("TESSERACT_CMD")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def preprocess_image(image):
    """Create OCR-friendly versions without retaining huge image dimensions."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image.thumbnail((2200, 2200))
    image = ImageOps.grayscale(image)
    image = ImageOps.autocontrast(image)
    image = ImageEnhance.Contrast(image).enhance(1.4)
    image = image.filter(ImageFilter.SHARPEN)

    variants = [image]
    variants.append(image.point(lambda pixel: 255 if pixel > 165 else 0))
    return variants


def run_ocr(image, language="eng"):
    """OCR using the requested installed Tesseract language."""
    best_text = ""
    best_confidence = -1

    for variant in preprocess_image(image):
        data = pytesseract.image_to_data(
            variant,
            lang=language,
            config="--oem 3 --psm 3",
            output_type=pytesseract.Output.DICT,
        )

        confidences = []
        for value in data.get("conf", []):
            try:
                score = float(value)
                if score >= 0:
                    confidences.append(score)
            except (TypeError, ValueError):
                pass

        text = pytesseract.image_to_string(
            variant, lang=language, config="--oem 3 --psm 3"
        ).strip()
        confidence = sum(confidences) / len(confidences) if confidences else 0

        if text and confidence > best_confidence:
            best_text = text
            best_confidence = confidence

    return best_text


def text_looks_unreliable(text):
    cleaned = text.strip()
    if len(cleaned) < 25:
        return True
    if cleaned.count("\ufffd") / max(len(cleaned), 1) > 0.01:
        return True
    visible = [char for char in cleaned if not char.isspace()]
    if visible and sum(char.isalnum() for char in visible) / len(visible) < 0.35:
        return True
    return False


def extract_pdf(file_bytes, language="eng", selected_page=None):
    """Extract selectable PDF text and OCR pages where needed."""
    try:
        document = fitz.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:
        raise ValueError("This PDF is invalid or cannot be opened.") from exc

    pages = []
    try:
        if document.page_count > MAX_PDF_PAGES:
            raise ValueError(f"PDFs may contain at most {MAX_PDF_PAGES} pages.")
        if document.page_count == 0:
            raise ValueError("This PDF contains no pages.")

        if selected_page is not None:
            try:
                page_index = int(selected_page) - 1
            except (TypeError, ValueError):
                raise ValueError("Choose a valid page number.")
            if page_index < 0 or page_index >= document.page_count:
                raise ValueError(f"Enter a page number from 1 to {document.page_count}.")
            page_items = [(page_index + 1, document[page_index])]
        else:
            page_items = list(enumerate(document, start=1))

        for page_number, page in page_items:
            text = page.get_text("text").strip()
            if text_looks_unreliable(text):
                pix = page.get_pixmap(
                    matrix=fitz.Matrix(2, 2),
                    colorspace=fitz.csRGB,
                    alpha=False,
                )
                image = Image.open(BytesIO(pix.tobytes("png")))
                ocr_text = run_ocr(image, language=language)
                if ocr_text.strip():
                    text = ocr_text.strip()

            if text:
                pages.append(f"Page {page_number}\n{text}")

        return "\n\n".join(pages), document.page_count
    finally:
        document.close()


def extract_image(file_bytes, language="eng"):
    try:
        with Image.open(BytesIO(file_bytes)) as source:
            source.load()
            return run_ocr(source, language=language).strip()
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError("OCR is unavailable because Tesseract is not installed.") from exc
    except pytesseract.TesseractError as exc:
        raise RuntimeError(
            "OCR could not run. Check that the selected Tesseract language is installed."
        ) from exc
    except (OSError, Image.DecompressionBombError, UnidentifiedImageError) as exc:
        raise ValueError("This image is invalid, unsupported, or too large to process.") from exc


def adapt_text(text, mode):
    """Apply lightweight formatting while preserving the original wording."""
    if mode == "adhd":
        paragraphs = [part.strip() for part in text.splitlines() if part.strip()]
        return "\n\n".join(f"• {paragraph}" for paragraph in paragraphs)
    return text


def simplify_text(text):
    """Basic conservative word substitutions; this is not generative AI."""
    replacements = {
        "in the event that": "if",
        "subsequent to": "after",
        "prior to": "before",
        "approximately": "about",
        "demonstrate": "show",
        "commence": "start",
        "terminate": "end",
        "utilize": "use",
        "require": "need",
    }
    result = text
    for original, replacement in replacements.items():
        result = re.sub(re.escape(original), replacement, result, flags=re.IGNORECASE)
    return result


@app.route("/", methods=["GET", "POST"])
def index():
    extracted_text = ""
    error = ""
    filename = ""
    image_description = ""
    mode = request.form.get("mode", "dyslexia")
    language = request.form.get("language", "eng")
    selected_page = request.form.get("page", "").strip()
    page_count = 0
    is_pdf = False

    if mode not in {"dyslexia", "blind", "lowvision", "adhd"}:
        mode = "dyslexia"
    if language not in {"eng", "hin", "eng+hin"}:
        language = "eng"

    if request.method == "POST":
        uploaded = request.files.get("file")
        if not uploaded or not uploaded.filename:
            error = "Please choose a file first."
        elif not allowed_file(uploaded.filename):
            error = "Upload a PDF, PNG, JPG, JPEG, or WEBP file."
        else:
            try:
                filename = secure_filename(uploaded.filename)
                file_bytes = uploaded.read()
                if not file_bytes:
                    raise ValueError("The uploaded file is empty.")

                is_pdf = filename.lower().endswith(".pdf")
                if is_pdf:
                    extracted_text, page_count = extract_pdf(
                        file_bytes, language=language,
                        selected_page=selected_page if selected_page else None,
                    )
                else:
                    extracted_text = extract_image(file_bytes, language=language)

                if not extracted_text.strip():
                    error = (
                        "No text was detected. Try a clearer, well-lit image, "
                        "or check that the required OCR language is installed."
                    )
                else:
                    extracted_text = adapt_text(extracted_text, mode)

            except (ValueError, RuntimeError) as exc:
                error = str(exc)
                app.logger.warning("Document processing issue: %s", exc)
            except pytesseract.TesseractNotFoundError:
                error = "OCR is unavailable because Tesseract is not installed."
                app.logger.exception("Tesseract executable not found")
            except Exception:
                app.logger.exception("Document processing failed")
                error = "We could not process this file. Check the Render logs and try another file."

    return render_template(
        "index.html",
        text=extracted_text,
        error=error,
        filename=filename,
        mode=mode,
        language=language,
        image_description=image_description,
        page_count=page_count,
        is_pdf=is_pdf,
        selected_page=selected_page,
    )


@app.route("/simplify", methods=["POST"])
def simplify_route():
    data = request.get_json(silent=True) or {}
    text = data.get("text", "")
    if not isinstance(text, str) or not text.strip():
        return jsonify({"error": "Please provide text."}), 400
    if len(text) > MAX_SIMPLIFY_CHARS:
        return jsonify({"error": "Text is too long to simplify at once."}), 413
    return jsonify({"text": simplify_text(text)})


@app.route("/download", methods=["POST"])
def download():
    text = request.form.get("text", "")
    if not text.strip():
        return "There is no text to download.", 400
    if len(text) > 2_000_000:
        return "Text is too large to download.", 413
    return send_file(
        BytesIO(text.encode("utf-8")),
        mimetype="text/plain; charset=utf-8",
        as_attachment=True,
        download_name="accessible_document.txt",
    )


@app.errorhandler(413)
def file_too_large(_error):
    return "File too large. Maximum upload size is 10 MB.", 413


if __name__ == "__main__":
    app.run(debug=False)
