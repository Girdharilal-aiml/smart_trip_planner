"""
Web interface for the Smart Trip Planner (Flask).

Run:   python app.py        then open http://127.0.0.1:5000
Optional environment variables (see .env.example): TRIP_PLANNER_HOST, TRIP_PLANNER_PORT, TRIP_PLANNER_DEBUG.
No API keys are needed: Open-Meteo (weather) and open.er-api.com (currency) are free public APIs.

This file only handles HTTP. All planning logic lives in recsys/service.py.
"""

import logging
import os

from flask import Flask, jsonify, render_template, request

from recsys.service import PlanningError, TripPlanningService

log = logging.getLogger("trip_planner")


def create_app(service=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024          # requests are tiny JSON documents
    svc = service or TripPlanningService.from_project()

    def body():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            raise PlanningError("Send a JSON object in the request body.")
        return data

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/destinations")
    def destinations():
        return jsonify({"destinations": svc.destinations(), "status": svc.status})

    @app.get("/api/users")
    def users():
        return jsonify({"users": svc.sample_users()})

    @app.get("/api/popular")
    def popular():
        return jsonify({"places": svc.popular_places(request.args.get("city", ""))})

    @app.post("/api/recommend")
    def recommend():
        return jsonify(svc.recommend(body()))

    @app.post("/api/plan")
    def plan():
        return jsonify(svc.plan(body()))

    @app.post("/api/expenses/summary")
    def expenses():
        return jsonify(svc.expense_summary(body()))

    @app.errorhandler(PlanningError)
    def planning_error(error):
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": "The request is too large."}), 413

    @app.errorhandler(404)
    def not_found(_):
        return jsonify({"error": "Not found."}), 404

    @app.errorhandler(Exception)
    def unexpected(error):
        log.exception("Unexpected error: %s", error)
        return jsonify({"error": "Something went wrong on the server. Please try again."}), 500

    return app


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    create_app().run(host=os.environ.get("TRIP_PLANNER_HOST", "127.0.0.1"),
                     port=int(os.environ.get("TRIP_PLANNER_PORT", "5000")),
                     debug=os.environ.get("TRIP_PLANNER_DEBUG", "0") == "1")
