import os

# A bucket named in a developer's .env must never be used by tests. load_dotenv
# keeps variables that already exist, so this wins as long as it runs first.
os.environ["DOCUMENTS_BUCKET"] = ""
