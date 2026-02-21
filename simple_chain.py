from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate


from langchain_core.output_parsers import StrOutputParser

from langchain_core.output_parsers import JsonOutputParser



hf_api = "use your key here "

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="MiniMaxAI/MiniMax-M2.5",
    task="text-generation",
    huggingfacehub_api_token=hf_api
)

model = ChatHuggingFace(llm=llm)



prompt = PromptTemplate(
    template='Generate 5 interesting facts about {topic}',
    input_variables=['topic']
)



parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({'topic':'cricket'})

print(result)

#chain.get_graph().print_ascii()