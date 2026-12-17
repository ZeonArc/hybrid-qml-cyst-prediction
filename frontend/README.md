# Frontend: Hybrid QML Cyst Dashboard

Built with React 19, Vite, TypeScript, Tailwind CSS v4, shadcn/ui (Base UI), Motion (Framer Motion), NumberFlow, Sonner, Recharts and Lucide.
Fonts are self-hosted through Fontsource: Archivo (variable width) for display and labels, Public Sans for text, and IBM Plex Mono for numbers.

The design follows a radiology light box. The page is a light, cool panel, and the scan sits in a dark film well with
DICOM-style corner annotations and a draggable wipe between the model's input and the Grad-CAM. Colour carries meaning only:
cyst is fluid blue, tumour is solid-tissue orange, and normal is graphite.
The app talks to the FastAPI backend in `../backend`. Nothing is mocked, and every result comes from the API.

## Commands

```bash
cd frontend
npm install                 # install dependencies
cp .env.example .env.local  # then edit VITE_API_BASE_URL if the API is not on http://127.0.0.1:8000
npm run dev                 # dev server on http://localhost:5173
npm run build               # type-check (tsc -b) + production build into dist/
npm run preview             # serve dist/ on http://localhost:4173
npx tsc -b                  # type-check only
```

The backend must allow the origin that serves the app (`QML_CORS_ORIGINS`; the defaults include ports 5173 and 4173).

## Structure

```
src/
  App.tsx                     state wiring: file, preview URL, session history, layout grid
  components/
    layout/      DashboardLayout (shell, toasts, motion config), Header, Disclaimer (research-use band)
    upload/      ImageUpload (slice picker + Read button), SessionHistory (readings this session)
    explainability/ GradCAMViewer   light box: compare wipe, Grad-CAM / input views, heat-map strength
    prediction/  PredictionPanel (verdict + "how far to trust this"), ProbabilityChart (animated bars),
                 ModelCard (held-out metrics, Recharts, confusion matrix; lazy-loaded), InferenceMetrics
    quantum/     QuantumTelemetry   one |0>-|1> gauge per qubit
    common/      LoadingState, ErrorMessage
    ui/          shadcn components in use: button, skeleton, slider, tabs, tooltip
  hooks/         useBackendStatus (polls /health), usePrediction (request state machine)
  services/predictionApi.ts   the only module that calls fetch; runtime response validation
  types/prediction.ts         TypeScript mirror of backend/schemas.py
  lib/           classes (class names/colours), validateFile, cn
```

## Contract

The app sends `POST {VITE_API_BASE_URL}/api/v1/predict` with the multipart field `file`. The response fields are typed in
`src/types/prediction.ts`, and `tests/test_api.py` fails if a backend field is missing from that file.
`GET /health` separates "backend reachable" from "trained model loaded".

## Notes

- The reliability text ("71 % of Normal readings were correct… found 27 % of tumours") comes from `/api/v1/model-info`
  under `evaluation`. The API serves it only when the evaluation report matches the loaded checkpoint. Otherwise the UI says
  the reliability is unknown.
- Session history lives in memory only and is lost when the tab closes.
- Motion respects the OS "reduce motion" setting (`MotionConfig reducedMotion="user"` plus a CSS fallback).
- Only PNG data URIs returned by the API are rendered as images (`isSafeImageUri`), so no HTML can be injected.
- Object URLs for previews are revoked on change or unmount, and duplicate submissions are ignored while a request runs.
- The theme is light only, apart from the dark film well for the scan. The app has visible contrast, focus rings, a skip link,
  `role="meter"` bars and a table fallback for the chart, but a full assistive-technology audit has not been done.
