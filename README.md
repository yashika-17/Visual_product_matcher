---
title: Visual Product Matcher
emoji: 🏃
colorFrom: purple
colorTo: red
sdk: gradio
sdk_version: 5.43.1
app_file: app.py
pinned: false
license: mit
short_description: A Gradio app for visual product matching using AI
---

---

# Visual Product Matcher

An AI-powered application that helps users find **visually similar products** based on text queries, image URLs, or uploaded images.
Built using **state-of-the-art vision-language models**, this project is designed to enhance product search and recommendation by bridging the gap between **visual and textual data**.

🔗 **Live Demo on Hugging Face Spaces:** [Visual Product Matcher](https://yashika17-visual-product-matcher.hf.space/)

---

## ✨ Features

* 🔍 **Text-based search** – Find products by entering a natural language query.
* 🖼️ **Image upload** – Upload an image to find visually similar products.
* 🌐 **Image URL support** – Provide an online image link for instant matching.
* ⚡ **Real-time matching** – Get results instantly, powered by Hugging Face models.
* 🎯 **Multi-modal capability** – Combines **NLP + Computer Vision** for smarter product recommendations.

---

## 🛠️ Tech Stack

* **Frontend & UI**: [Gradio](https://gradio.app/) for interactive interface
* **Backend & Model Hosting**: [Hugging Face Spaces](https://huggingface.co/spaces)
* **Core Models**: Vision-Language Models (e.g., CLIP) for text-to-image and image-to-image similarity
* **Languages**: Python

---

## 🚀 How It Works

1. **Text Input**

   * Enter a query like *“red sneakers with white sole”*
   * Model retrieves closest matching product images.

2. **Image Upload**

   * Upload a picture of a product.
   * Model finds visually similar items from the dataset.

3. **Image URL**

   * Paste an online image link.
   * Get instant visual matches without uploading files.

---

## 📂 Project Structure

```
├── app.py              # Main application script  
├── requirements.txt    # Dependencies  
├── README.md           # Project documentation  
              
```

---

## ⚙️ Installation & Setup (Run Locally)

1. Clone this repository:

   ```bash
   git clone https://github.com/your-username/visual-product-matcher.git
   cd visual-product-matcher
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the app:

   ```bash
   python app.py
   ```



---

## 📊 Example Usage

**Text Query:**
Input → *“black leather handbag”*
Output → Matching handbags with similar design

**Image Upload:**
Input → Photo of white sneakers
Output → Closest sneaker images in dataset

---

## 🌟 Future Improvements

* Add support for **multi-product comparison**
* Expand product dataset for better coverage
* Deploy as a **full-stack web app** with database support
* Integrate **personalized recommendations** based on user history

---

## 👩‍💻 Author

**Yashika Agnihotri**

* 🎓 Computer Science Engineering (AI & ML specialization)
* 💡 Passionate about AI, ML, and real-world applications
* 🔗 [LinkedIn](https://www.linkedin.com/in/yashika-agnihotri-184077254/) | [GitHub](https://github.com/yashika-17)

---

## 📜 License

This project is licensed under the MIT License – feel free to use and modify it.

---




Check out the configuration reference at https://huggingface.co/docs/hub/spaces-config-reference
