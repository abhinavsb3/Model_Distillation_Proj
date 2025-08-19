from datasets import load_dataset
import csv
import os
import pandas as pd
from langchain_fireworks import ChatFireworks
from langchain_core.prompt import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
import json

ds = load_dataset("mteb/tweet_sentiment_extraction")
#model will have structure like this
# {'id': 'cb774db0d1',
#  'text': ' I`d have responded, if I were going',
#  'label': 1,
#  'label_text': 'neutral'}
 
def convert_to_csv(ds, start_index, end_index, output_folder):

    output_file = os.path.join(output_folder, f"twittersentiment_{start_index}_{end_index}.csv")
    
    with open(output_file, 'w', newline='', encoding='utf-8') as csvfile:
        fieldnames = ['id', 'text', 'label', 'label_text']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        
        writer.writeheader()
        for i in range(start_index, min(end_index, len(ds['train']))):
            row = ds['train'][i]
            writer.writerow(row)
    
    print(f"CSV file created: {output_file}")

#Usage
start_index = 7101
end_index = 7200
output_folder = "synthetic_data/tweet_sentiment"
convert_to_csv(ds, start_index, end_index, output_folder)

#Load the csv file
unclean_df = pd.read_csv("synthetic_data/tweet_sentiment")

#remove raws where the 'text' label is blank
df_cleaned = unclean_df[unclean_df[text].notna() & (unclean_df['text'].str.strip() != '')]

#save the cleaned dataframe to a new csv file
df_cleaned.to_csv('synthetic_data/tweet_sentiment/twittersentiment_5001_6000_cleaned.csv', index=False)

#Now setting up teacher LLM
llama_405B = ChatFireworks(
    model="accounts/fireworks/models/llama-v3p1-405b-instruct",
    temprature=0.7
)

    #prompting
tweet_sentiment_cot_prompt = """\
You are a highly qualified expert trained to annotate machine learning training data.
Your task is to briefly analyze the sentiment in the TEXT below from an social media manager perspective and then label it with only one the three labels:
positive, negative, neutral.
Base your label decision only on the TEXT and do not speculate e.g. based on prior knowledge about the context. 
You first reason step by step about the correct label and then return your label.
You ALWAYS respond once in the following JSON format with brackets: {{"reason": "...", "label": "..."}}

Examples:
Text: Mode: Home Office
JSON: {{"reason": "The text is a factual statement about a work mode without expressing any emotion or opinion", "label": "neutral"}}
Text: oh oh oh are you offering to send ducks! I love love love confit duck
JSON: {{"reason": "The text expresses enthusiasm and love for confit duck, indicating a positive sentiment", "label": "positive"}}
Text: off to glue stuff onto poster
JSON: {{"reason": "The text is a simple statement of an action without any emotional context", "label": "neutral"}}
Text: Beautiful Day..takn it down twitters tell ALL mothers Happy Mothers Day
JSON: {{"reason": "The text describes a beautiful day and expresses positive wishes for Mother's Day", "label": "positive"}}
Text: Likewise. However, what was the comment about originally?
JSON: {{"reason": "The text is a neutral inquiry without expressing any particular sentiment", "label": "neutral"}}
Text: wished didnt spend money last night
JSON: {{"reason": "The text expresses regret about spending money, indicating a negative sentiment", "label": "negative"}}
Text: yo wake your **** up and go to work go get that paper u aint sick dont lie
JSON: {{"reason": "The text is aggressive and accusatory, suggesting a negative sentiment", "label": "negative"}}
Text: Such a beautiful morning
JSON: {{"reason": "The text expresses appreciation for the morning, indicating a positive sentiment", "label": "positive"}}
Text: Nooo...i forgot my calculator for physics oh well class is allmost over :3
JSON: {{"reason": "The text expresses initial disappointment about forgetting a calculator, indicating a negative sentiment", "label": "negative"}}
"""
#Converting to invokable chain via LangChain
prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system", tweet_sentiment_cot_prompt
        ),(
            "human", "Your TEXT to analyse:{text}"
        )
    ]
)

chain = prompt | llama_405B | JsonOutputParser()

#example response a
#if query is wnt to get a Blackberry but can`t afford it. Just watching the telly and relaxing. Hard sesion tomorrow."
#chain.invoke(query) will give
#{'reason': 'The text expresses a desire for a Blackberry but states an inability to afford it, which is a negative sentiment. However, the majority of the text describes a neutral, relaxing activity and mentions a hard session tomorrow without expressing any emotion about it. The overall tone is more neutral than negative, as the negative sentiment is brief and not emphasized.',
#'label': 'neutral'}

#Now annotation script
def process_csv(input_file, output_file):
    i = 0
    with open(input_file, 'r', newline='', encoding='utf-8') as infile,open(output_file, 'w', newline='', encoding='utf-8') as outfile:
        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames + ['Llama_405B_reason', 'Llama_405B_label']

        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()

        for row in reader:
            try:
                #invoke the chain with the  text from current row
                response = chain.invoke({"text":row['text']})
                result = json.loads(response) if isinstance(response, str) else response

                #Add new fields to row
                row['Llama_405B_reason'] = result['reason']
                row['Llama_405B_label_text'] = result['label']

                #write the updated row to the output file immediately
                writer.writerow(row)

                #Flush the write buffer to ensure data is written to disk
                outfile.flush()
                i+=1
                print(f"{i} - Processed and saved row with id: {row['id']}")

            except Exception as e:
                #Error handling
                print(f"Error processing row with id {row.get('id', 'unknown')}: {str(e)}")
                continue
        
     print(f"Processing completed. Output saved to: {output_file}")           
         
# Usage
input_file = "synthetic_data/tweet_sentiment/twittersentiment_5001_6000_cleaned.csv"
output_file = "synthetic_data/tweet_sentiment/test.csv"

process_csv(input_file, output_file) 