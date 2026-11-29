from fastapi import FastAPI, Request

app = FastAPI()

@app.get("/")
async def home():
    return {"message": "server is running"}


@app.post("/webhook")
async def github_webhook(request: Request):
    event = request.headers.get("X-GitHub-Event", "unknown")
    payload = await request.json()
    return {"received": True, "event": event, "action": payload.get("action")}
