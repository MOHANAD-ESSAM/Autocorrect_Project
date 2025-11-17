# AutoCorrect on Arabic

An intelligent Arabic text autocorrection system powered by fine-tuned MARBERT (Masked Language Model) that automatically detects and corrects spelling errors in Arabic text.

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Architecture](#model-architecture)
- [Installation](#installation)
- [Usage](#usage)
- [Performance](#performance)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Examples](#examples)
- [Contributing](#contributing)

## 🎯 Overview

This project implements an Arabic autocorrection system that uses a fine-tuned BERT-based model (MARBERT) to identify and correct spelling mistakes in Arabic text. The system combines:

- **Masked Language Modeling (MLM)** for context-aware error detection
- **Vocabulary-based filtering** for efficient error identification
- **Levenshtein distance** for optimal candidate selection
- **Arabic text normalization** for handling various Arabic character variants

## ✨ Features

- 🔍 **Intelligent Error Detection**: Uses MLM probability scores to identify misspelled words
- 📝 **Context-Aware Corrections**: Leverages sentence context for accurate corrections
- 🎨 **User-Friendly GUI**: Tkinter-based graphical interface for easy interaction
- 🔤 **Arabic Normalization**: Handles various Arabic character variants (Hamza, Alef, etc.)
- ⚡ **GPU Support**: Automatically utilizes CUDA if available for faster inference
- 📊 **Comprehensive Evaluation**: Built-in evaluation metrics for model performance

## 🏗️ Model Architecture

### Base Model
- **Model**: `UBC-NLP/MARBERT` (Arabic BERT)
- **Architecture**: BERT-based Masked Language Model
- **Task**: Fine-tuned for Arabic text autocorrection

### Training Configuration
- **Learning Rate**: 3e-5
- **Epochs**: 10
- **Batch Size**: 16 (with gradient accumulation steps: 4)
- **Optimizer**: Adafactor
- **MLM Probability**: 0.15
- **Mixed Precision**: FP16 enabled
- **Max Sequence Length**: 128 tokens

### Dataset
- **Size**: 111,728 Arabic text samples
- **Preprocessing**: Text normalization, duplicate removal, length filtering (>5 words)

## 📦 Installation

### Prerequisites
- Python 3.7+
- CUDA-capable GPU (optional, for faster inference)

### Required Packages

```bash
pip install torch transformers pandas numpy
pip install python-Levenshtein
pip install datasets  # For training (optional)
```

### For GUI Application
```bash
pip install tkinter  # Usually comes with Python
```

## 🚀 Usage

### Command Line / Python Script

```python
from transformers import AutoTokenizer, AutoModelForMaskedLM
import torch
import pandas as pd
from gui_app import pipeline, data_vocab, preprocess

# Load model
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "my_model"
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForMaskedLM.from_pretrained(model_path).to(device)
model.eval()

# Load dataset and build vocabulary
df = pd.read_csv("arabic_dataset_classifiction/arabic_dataset_classifiction.csv")
df = df.dropna().drop_duplicates()
df["text"] = df["text"].apply(preprocess)
vocab = data_vocab(df, min_freq=3)

# Correct text
input_text = "وززارة النربية والتعليم تعلن عن تعطبل الدراسة"
corrected_text, corrections = pipeline(input_text, vocab, verbose=True)
print(f"Corrected: {corrected_text}")
```

### GUI Application

Run the graphical interface:

```bash
python gui_app.py
```

**Note**: Update the file paths in `gui_app.py` (lines 12 and 19-20) to match your local directory structure.

### GUI Features
- **Input Field**: Multi-line text input for Arabic text
- **Correction Button**: Processes and corrects the input text
- **Output Display**: Shows original text, corrected text, and detailed corrections
- **RTL Support**: Right-to-left text alignment for Arabic

## 📊 Performance

### Evaluation Metrics

Based on test dataset evaluation:

- **Word-Level Accuracy**: 84.62%
- **Word-Level F1 Score**: 84.62%
- **Sentence-Level Accuracy**: 62.50%

### Example Corrections

| Original (Incorrect) | Corrected |
|---------------------|-----------|
| وززارة النربية | وزارة التربية |
| تعطبل الدراسة | تعطيل الدراسة |
| السسبت | السبت |
| الحالييه | الحالية |
| المعلمون | المعلمين |
| الططلاب | الطلاب |
| الفنسي | الفرنسي |
| الحميس | الخميس |
| القتتل | القتل |

## 📁 Project Structure

```
AutoCorrect-On-Arabic-master/
│
├── gui_app.py                          # Main GUI application
├── Arabic_Autocorrect_Final_Version.ipynb  # Training notebook
├── Tests.txt                           # Test cases
├── README.md                           # This file
│
├── my_model/                           # Fine-tuned model directory
│   ├── config.json
│   ├── model.safetensors
│   ├── tokenizer_config.json
│   ├── tokenizer.json
│   ├── vocab.txt
│   ├── special_tokens_map.json
│   └── training_args.bin
│
└── arabic_dataset_classifiction/
    └── arabic_dataset_classifiction.csv  # Training dataset
```

## 🔧 Technical Details

### Error Detection Algorithm

1. **Vocabulary Check**: Words not in vocabulary are flagged as potential errors
2. **Hamza Normalization**: Normalizes Arabic Hamza variants for better matching
3. **MLM Probability**: Uses masked language model to compute word probability in context
4. **Threshold Filtering**: Words with probability < 0.28 are considered misspelled

### Correction Algorithm

1. **Mask Generation**: Creates masked sentences for each misspelled word
2. **Top-K Prediction**: Generates top 25 candidate corrections using MLM
3. **Arabic Filtering**: Filters candidates to contain only Arabic characters (2+ chars)
4. **Levenshtein Selection**: Selects candidate with minimum edit distance from original

### Text Preprocessing

- Normalizes Alef variants (أ, إ, آ → ا)
- Removes non-Arabic characters
- Cleans extra whitespace
- Filters short sentences (< 5 words)

### Vocabulary Building

- Extracts word frequencies from dataset
- Filters words with frequency < 3 (configurable)
- Used for efficient error detection

## 💡 Examples

### Example 1: Educational Text
```python
input_text = "وززارة النربية والتعليم تعلن عن تعطبل الدراسة رسميا يوم السسبت"
# Output: "وزارة التربية والتعليم تعلن عن تعطيل الدراسة رسميا يوم السبت"
# Corrections: وززارة→وزارة, النربية→التربية, تعطبل→تعطيل, السسبت→السبت
```




### Areas for Improvement
- Enhanced error detection algorithms
- Support for more Arabic dialects
- Improved handling of proper nouns
- Better context understanding
- Performance optimizations





## 🙏 Acknowledgments

- **MARBERT**: UBC-NLP for the pre-trained Arabic BERT model
- **Hugging Face**: For the Transformers library
- **Dataset**: Arabic text classification dataset used for training

## 📚 References

- MARBERT: Arabic BERT Model (UBC-NLP)
- BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding
- Levenshtein Distance Algorithm for string similarity



