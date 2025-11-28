import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
    classifier = pipeline("sentiment-analysis")
    return classifier

def preprocess_text(text: str) -> str:
    """
    Basic text normalization + slang handling for better sentiment detection.
    """
    text = text.strip()

  
    lowered = text.lower()

    slang_map = {
        "goated": "amazing",
        "fire": "amazing",
        "lit": "awesome",
        "mid": "average",
        "w take": "good opinion",
        "l take": "bad opinion",
        "w": "win",
        "l": "loss",
        "cracked": "very skilled",
        "based": "good",
        "pog": "amazing",
        "poggers": "amazing",
        "dope": "very good",
        "banger": "very good",
        "dub": "win",
        "mass": "very good",
        "op": "overpowered and good",
        "no cap": "truly",
        "on god": "seriously",
        "chopped":"ugly"
    }

    for slang, replacement in slang_map.items():
       
        lowered = lowered.replace(slang, replacement)

    return lowered

def main():
    st.title("Sentiment Analysis")
    st.write("Enter some text and I’ll analyze its sentiment for you.")
    

    user_input = st.text_area("Your text:", "")

    if st.button("Analyze Sentiment"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            processed_text = preprocess_text(user_input)
            classifier = load_model()

            result = classifier(processed_text)[0]
            label = result["label"]
            score = result["score"]

            st.subheader("Result")
            

            st.write(f"**Sentiment:** {label}")
            st.write(f"**Confidence:** {score:.2f}")

            if label == "POSITIVE":
                st.success("This text seems positive 🙂")
            elif label == "NEGATIVE":
                st.error("This text seems negative 🙁")
            else:
                st.info("This text seems neutral 😐")

if __name__ == "__main__":
    main()
