from datasets import load_dataset
import pandas as pd
import json
from smolagents import Tool

from tqdm import tqdm
import os


class PrefectureInfoTool(Tool):
    name = "get_prefecture_info"
    description = "Use this tool to retrieve prefecture (French administrative region) information from a postal code. The tool returns the prefecture's official URL and address. Only provide a postal code as input, and the output will be a string containing the prefecture's URL and address. If no prefecture is found for the given postal code, return None."

    inputs = {
        "postal_code": {
            "type": "string",
            "description": "A valid postal code (e.g., '75001' for France). Must be a properly formatted postal code string.",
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
                if len(row["urls"]) > 0:
                    return "URL: {urls}\nAddress: {addresses}".format(
                        urls=row["urls"][0], addresses=row["addresses"][0]
                    )
                else:
                    return "No URL found. Address: {addresses}".format(
                        addresses=row["addresses"][0]
                    )
        return None


if __name__ == "__main__":
    tool = PrefectureInfoTool()
    postal_code = "76160"
    result = tool.forward(postal_code)
    print(f"Result for postal code {postal_code}:\n{result}")
