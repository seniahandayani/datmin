from pyngrok import ngrok

ngrok.set_auth_token("3DvD2t7Hp2PowjxAxFZRgpRty7p_4zWZ3hivoPJYaf7VG7jFA")
public_url = ngrok.connect(8501)
print(f"🌐 URL Publik: {public_url}")