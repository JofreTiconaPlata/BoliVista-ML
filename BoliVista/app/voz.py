def anunciar(texto: str) -> str | None:
    try:
        import pyttsx3
        motor = pyttsx3.init()
        motor.say(texto)
        motor.runAndWait()
    except Exception as error:
        return f"No se pudo reproducir la voz: {error}"
    return None
