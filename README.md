# AbstractAI

An AI-powered document summarization web application that uses the BART (Bidirectional and Auto-Regressive Transformers) model to generate concise summaries of academic papers and documents.

## Features

- 📄 **Multi-format Support**: Upload PDF or DOCX files for summarization
- 🤖 **AI-Powered**: Utilizes Facebook's BART-large-CNN model for high-quality abstractive summarization
- ⚡ **Customizable Length**: Specify desired summary word count
- 🧹 **Smart Preprocessing**: Automatically removes URLs, references, and metadata
- 🌐 **Web Interface**: User-friendly interface with real-time processing feedback
- 🚀 **GPU Support**: Automatically uses CUDA if available for faster processing

## Technology Stack

- **Backend**: Flask (Python web framework)
- **AI Model**: BART-large-CNN (Hugging Face Transformers)
- **Document Processing**: 
  - `pdfplumber` for PDF extraction
  - `python-docx` for Word document extraction
- **Deep Learning**: PyTorch
- **Frontend**: HTML, CSS, JavaScript

## Prerequisites

- Python 3.7 or higher
- pip (Python package installer)
- Optional: CUDA-compatible GPU for faster processing

## Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/Cleo-11/AbstractAI.git
   cd AbstractAI
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install required dependencies**
   ```bash
   pip install flask pdfplumber python-docx transformers torch
   ```

## Usage

1. **Start the Flask server**
   ```bash
   python app.py
   ```

2. **Access the application**
   - Open your web browser and navigate to: `http://localhost:8080`

3. **Summarize a document**
   - Click "Choose File" and select a PDF or DOCX file
   - Enter the desired summary length (in words)
   - Click "Summarize" and wait for the AI to generate the summary
   - The summary will appear below the form

## API Documentation

### POST `/summarize`

Generates a summary of the uploaded document.

**Request:**
- Content-Type: `multipart/form-data`
- Parameters:
  - `file`: PDF or DOCX file (required)
  - `word_length`: Desired summary length in words (required, integer)

**Response:**
```json
{
  "summary": "Generated summary text..."
}
```

**Error Response:**
```json
{
  "error": "Unsupported file format. Please provide a PDF or DOCX file."
}
```

### GET `/`

Serves the main HTML interface.

## Project Structure

```
AbstractAI/
├── app.py              # Flask application and backend logic
├── static/             # Frontend assets
│   ├── index.html      # Main HTML page
│   └── styles.css      # CSS styling
└── README.md           # Project documentation
```

## How It Works

1. **Document Upload**: User uploads a PDF or DOCX file through the web interface
2. **Text Extraction**: The application extracts text content using specialized libraries
3. **Preprocessing**: Text is cleaned to remove URLs, citations, and metadata
4. **Tokenization**: The BART tokenizer converts text into model-compatible format
5. **Summarization**: The BART model generates an abstractive summary using beam search
6. **Output**: The summary is returned and displayed to the user

## Model Details

The application uses the `facebook/bart-large-cnn` model, which is:
- Pre-trained on CNN/DailyMail dataset
- Optimized for abstractive summarization
- Capable of generating coherent, human-like summaries
- Uses beam search with length penalty for better quality

## Configuration

The application can be configured by modifying `app.py`:
- **Port**: Change `port=8080` in `app.run()`
- **Host**: Modify `host='0.0.0.0'` to restrict access
- **Debug Mode**: Set `debug=False` for production
- **Model**: Replace `facebook/bart-large-cnn` with other Hugging Face models

## Limitations

- Maximum input text length: 1024 tokens (due to BART model constraints)
- Processing time varies based on document length and hardware
- First run downloads the model (~1.6GB), which may take time

## Troubleshooting

**Issue**: Model download is slow
- **Solution**: Ensure stable internet connection; model is cached after first download

**Issue**: Out of memory errors
- **Solution**: Reduce document size or use CPU instead of GPU

**Issue**: Unsupported file format error
- **Solution**: Ensure file is valid PDF or DOCX format

## Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## License

This project is open source and available for educational and research purposes.

## Acknowledgments

- [Hugging Face](https://huggingface.co/) for the Transformers library and BART model
- [Facebook AI](https://ai.facebook.com/) for developing the BART model
- Contributors to pdfplumber and python-docx libraries