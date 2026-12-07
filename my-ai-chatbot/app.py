import streamlit as st

st.title("Greeting App")

name = st.text_input("What is your name?")

if name:
    st.write(f"Hello, {name}! Welcome to the world of Streamlit.")