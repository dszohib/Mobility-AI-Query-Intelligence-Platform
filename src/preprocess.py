import json

def preprocess(df):

    # remove missing rows
    df = df.dropna(subset=["query", "intent_family"])

    # ensure query is string
    df["query"] = df["query"].astype(str)

    # remove very short queries
    df = df[df["query"].str.len() > 3]

    # parse JSON columns safely
    def safe_json(x):
        try:
            return json.loads(x)
        except:
            return {}

    df["tool_list"] = df["tool_list"].apply(safe_json)
    df["route_ans"] = df["route_ans"].apply(safe_json)

    return df