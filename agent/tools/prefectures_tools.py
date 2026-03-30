from datasets import load_dataset
import pandas as pd
import json
from smolagents import Tool

from tqdm import tqdm
import os


class PrefectureInfoTool(Tool):
    name = "prefecture_info"
    description = "Tool to get prefecture information based on postal code. Input should be a postal code (string). Output is the prefecture's URL and address."
    inputs = {
        "postal_code": {
            "type": "string",
            "description": "Postal code to find the corresponding prefecture information",
        }
    }
    output_type = "string"

    def __init__(self):
        super().__init__()
        if not os.path.exists("prefectures_data.json"):
            prefecture_df = self._build_prefecture_dataframe(
                save_path="prefectures_data.json"
            )
        else:
            prefecture_df = pd.read_json("prefectures_data.json", lines=True)
        self.prefecture_df = prefecture_df

    def _build_prefecture_dataframe(self, save_path="prefectures_data.json"):
        dataset = load_dataset(
            "AgentPublic/local-administrations-directory", split="train"
        )
        prefecture_data = dataset.filter(
            lambda x: x["name"].lower().startswith("préfecture")
        )

        df = pd.DataFrame(prefecture_data)
        df["addresses"] = df["addresses"].apply(
            lambda x: json.loads(x) if isinstance(x, str) else x
        )
        df["postal_codes"] = df["addresses"].apply(
            lambda x: (
                [addr.get("code_postal") for addr in x] if isinstance(x, list) else []
            )
        )
        df["addresses"] = df["addresses"].apply(
            lambda x: (
                [
                    f"{addr['adresse']}, {addr['commune']}"
                    for addr in x
                    if isinstance(addr, dict)
                ]
                if isinstance(x, list)
                else []
            )
        )

        df = df[["name", "addresses", "postal_codes", "urls"]]
        df.to_json(save_path, orient="records", lines=True)

        return df

    def forward(self, postal_code):
        for _, row in self.prefecture_df.iterrows():
            if postal_code[:2] in [pc[:2] for pc in row["postal_codes"]]:
                return "URL: {urls}\nAddress: {addresses}".format(
                    urls=row["urls"], addresses=", ".join(row["addresses"])
                )
        return None
