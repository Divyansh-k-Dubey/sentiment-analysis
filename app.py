import streamlit as st
from transformers import pipeline

@st.cache_resource
def load_model():
 
    classifier = pipeline("sentiment-analysis")
    return classifier

def main():
    st.title("Sentiment Analysis")
    st.write("Enter some text and I’ll analyze its sentiment for you.")

    user_input = st.text_area("Your text:", "")

    if st.button("Analyze Sentiment"):
        if not user_input.strip():
            st.warning("Please enter some text to analyze.")
        else:
            classifier = load_model()
            result = classifier(user_input)[0]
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
