import os
from ibm_watson_machine_learning.foundation_models import Model
from ibm_watson_machine_learning.metanames import GenTextParamsMetaNames as GenParams

my_credentials = {
    "url": "https://us-south.ml.cloud.ibm.com"
}

params = {
    GenParams.MAX_NEW_TOKENS: 512,
    GenParams.TEMPERATURE: 0.5,
    GenParams.DECODING_METHOD: "sample"
}

LLAMA3_model = Model(
    model_id = 'meta-llama/llama-3-2-11b-vision-instruct',
    credentials = my_credentials,
    params = params,
    project_id = "skills-network",
)

prompt = "Provide a list of tips for reading books effectively."
generated_response = LLAMA3_model.generate_text(prompt=prompt)
print(generated_response)