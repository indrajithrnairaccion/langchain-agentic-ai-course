import os

from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
#from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_ollama import ChatOllama


load_dotenv()


def main():
    print("Hello from langchain-course!")

    information = "Elon Musk is a businessman, investor, and entrepreneur born on June 28, 1971, in Pretoria. He is best known for leading innovative technology companies such as [Tesla](https://www.tesla.com?utm_source=chatgpt.com), which focuses on electric vehicles and sustainable energy, and [SpaceX](https://www.spacex.com?utm_source=chatgpt.com), a private aerospace company developing reusable rockets and spacecraft for space exploration. Musk was also involved in the creation of the online payment platform [PayPal](https://www.paypal.com?utm_source=chatgpt.com) and later acquired and rebranded [X (formerly Twitter)](https://x.com?utm_source=chatgpt.com). In addition, he is associated with ventures such as [Neuralink](https://neuralink.com?utm_source=chatgpt.com), which develops brain-computer interface technology, and [The Boring Company](https://www.boringcompany.com?utm_source=chatgpt.com), which focuses on transportation infrastructure. Known for ambitious goals such as enabling human settlement on Mars and advancing artificial intelligence, Musk has become one of the most influential figures in modern technology. His achievements have earned him widespread recognition, while his public statements, management style, and business decisions have also made him a controversial figure. Despite differing opinions about him, Musk's impact on industries such as transportation, energy, space exploration, and AI is significant and continues to shape technological development worldwide."

    summary_template = """
    given the information {information} about a person i want you to draft:
    1. A short summary about them
    2. Two interesting facts about them
    """

    summary_prompt_template = PromptTemplate(
        input_variables=["information"], template=summary_template
    )

#    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)
    llm = ChatOllama(model="gemma4:latest", temperature=0)

    chain = summary_prompt_template | llm

    response = chain.invoke(input={"information": information})
    print(response.content)


if __name__ == "__main__":
    main()
