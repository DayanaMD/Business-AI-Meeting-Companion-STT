import torch
import os
import gradio as gr
from transformers import pipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from ibm_watson_machine_learning.foundation_models.extensions.langchain import WatsonxLLM
from ibm_watson_machine_learning.foundation_models.utils.enums import DecodingMethods
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams
from ibm_watson_machine_learning.foundation_models import Model

#######------------- LLM -------------####
my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com"
}

params = {
    GenParams.MAX_NEW_TOKENS: 800,
    GenParams.TEMPERATURE: 0.1
}

# Използваме правилния Llama 3 модел
LLAMA3_model = Model(
    model_id = 'meta-llama/llama-3-2-11b-vision-instruct',
    credentials = my_credentials,
    params = params,
    project_id = "skills-network",
)

llm = WatsonxLLM(LLAMA3_model)

#######------------- Изчистен Prompt Template за Llama 3 -------------####
temp = """You are a helpful assistant. Review the provided context and list the key points with details.

Context: {context}

Key Points Gaza:"""

pt = PromptTemplate(
    input_variables=["context"],
    template=temp
)

prompt_to_LLAMA3 = LLMChain(llm=llm, prompt=pt)

#######------------- Speech2text -------------####
def transcript_audio(audio_file):
    pipe = pipeline(
        "automatic-speech-recognition",
        model = "openai/whisper-tiny.en",
        chunk_length_s = 30,
    )
    
    transcript_txt = pipe(audio_file, batch_size=8)["text"]
    response = prompt_to_LLAMA3.invoke({"context": transcript_txt}) 
    
    if isinstance(response, dict) and "text" in response:
        result = response["text"]
    else:
        result = str(response)

    return result

#######------------- Gradio Интерфейс -------------####
audio_input = gr.Audio(sources="upload", type="filepath")
output_text = gr.Textbox(lines=10, label="Summary & Key Points")

iface = gr.Interface(
    fn = transcript_audio,
    inputs = audio_input,
    outputs = output_text,
    title = "Audio Transcription & Summarization App",
    description = "Upload your meeting audio file to get key points instantly.",
)

iface.launch(server_name="0.0.0.0", server_port=7860)
