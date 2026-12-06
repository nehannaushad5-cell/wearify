from flask import jsonify


def success_response(
    data: dict | list | None = None,
    message: str | None = None,
    status_code: int = 200,
):
    payload: dict = {"status": "success"}
    if message is not None:
        payload["message"] = message
    if data is not None:
        payload["data"] = data
    return jsonify(payload), status_code


def error_response(
    code: str,
    message: str,
    status_code: int = 400,
    details: dict | None = None,
):
    error_body: dict = {
        "code": code,
        "message": message,
    }
    if details:
        error_body["details"] = details
    return jsonify({"status": "error", "error": error_body}), status_code
