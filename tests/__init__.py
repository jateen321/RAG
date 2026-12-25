import os

# A bucket named in a developer's .env must never be used by tests. load_dotenv
# keeps variables that already exist, so this wins as long as it runs first.
os.environ["DOCUMENTS_BUCKET"] = ""
# The same for the Gemini key: a test that forgets a stub must fail, not spend quota.
os.environ["GEMINI_API_KEY"] = "test-key-gemini-is-never-called"
