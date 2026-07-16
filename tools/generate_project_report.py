from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Iterable

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "deliverables" / "ai_designer_project_report.pdf"


@dataclass(frozen=True)
class Section:
    title: str
    paragraphs: tuple[str, ...]


def main() -> None:
    styles = build_styles()
    story = []

    story.extend(build_cover(styles))
    story.append(PageBreak())
    story.extend(build_body(styles))
    story.append(PageBreak())
    story.extend(build_references(styles))

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUTPUT),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="AI Designer Project Report",
        author="Codex",
    )
    doc.build(story, onFirstPage=draw_footer, onLaterPages=draw_footer)


def build_styles():
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="CoverTitle",
            parent=styles["Title"],
            fontName="Helvetica-Bold",
            fontSize=26,
            leading=32,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#0f172a"),
            spaceAfter=10,
        )
    )
    styles.add(
        ParagraphStyle(
            name="CoverSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=12,
            leading=16,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#334155"),
            spaceAfter=8,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Meta",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=13,
            alignment=TA_CENTER,
            textColor=colors.HexColor("#475569"),
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionTitle",
            parent=styles["Heading1"],
            fontName="Helvetica-Bold",
            fontSize=16,
            leading=20,
            textColor=colors.HexColor("#0f172a"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Body",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=10.2,
            leading=14,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#111827"),
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Small",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=9,
            leading=12,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#374151"),
            spaceAfter=4,
        )
    )
    styles.add(
        ParagraphStyle(
            name="Ref",
            parent=styles["BodyText"],
            fontName="Helvetica",
            fontSize=8.4,
            leading=11,
            alignment=TA_LEFT,
            textColor=colors.HexColor("#111827"),
            leftIndent=0,
            firstLineIndent=0,
            spaceAfter=3,
        )
    )
    return styles


def build_cover(styles):
    today = date.today().strftime("%d %B %Y")
    items = [
        ("Project", "AI Designer / V-Rchitect Studio"),
        ("Document", "One-Screen 360 Studio Remaster Project Report"),
        ("Focus", "React / Electron cockpit UI, 360 viewer, generation overlay, chat, and theme system"),
        ("Date", today),
    ]

    table = Table(
        [[Paragraph(f"<b>{k}</b>", styles["Small"]), Paragraph(v, styles["Small"])] for k, v in items],
        colWidths=[32 * mm, 120 * mm],
        hAlign="CENTER",
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.whitesmoke),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )

    return [
        Spacer(1, 18 * mm),
        Paragraph("AI Designer", styles["Meta"]),
        Spacer(1, 4 * mm),
        Paragraph("One-Screen 360 Studio Remaster", styles["CoverTitle"]),
        Paragraph("Project Report for Thesis and Presentation Use", styles["CoverSubtitle"]),
        Spacer(1, 10 * mm),
        Paragraph(
            "This report explains the current desktop architecture, the 360-first cockpit interface, project and variant workflow, theme persistence, camera movement, generation overlays, and the backend services that support the system.",
            styles["Body"],
        ),
        Spacer(1, 10 * mm),
        table,
        Spacer(1, 10 * mm),
        Paragraph(
            "Primary implementation target: the React + Electron desktop frontend under <b>desktop/</b> with the FastAPI backend under <b>backend/</b>.",
            styles["Body"],
        ),
        Spacer(1, 6 * mm),
        Paragraph(
            "Prepared as a concise technical document so the project can be reused later for thesis writing, viva preparation, and presentation slides.",
            styles["Body"],
        ),
    ]


def build_body(styles):
    sections = [
        Section(
            "1. Abstract",
            (
                "The project is an AI-assisted interior and exterior design studio built for desktop use. The current remaster shifts the product away from a conventional dashboard and toward a scene-first cockpit where the 360 panorama becomes the visual base layer and all controls float over it. The interface is organized to feel closer to a VR application or a design tool than a standard web page.",
                "The system combines project management, 360 panorama viewing, generation batches, variant review, chatbot assistance, and about information in one screen. A separate loading mini-game is preserved and shown as an in-context overlay while variants are being generated. The overall goal is to keep the workflow immersive, fast, and presentation-friendly.",
            ),
        ),
        Section(
            "2. Problem Statement",
            (
                "Earlier layouts in this type of project often separate projects, viewer, chat, and generation into different pages. That creates unnecessary navigation friction and weakens the sense of immersion. For a 360 design product, the user should not feel as if they are switching web pages; instead, they should feel as if they are operating inside a control cockpit.",
                "The remaster therefore focuses on reducing page hopping, increasing spatial hierarchy, and keeping the scene visible at all times. This is especially important for a 360-first workflow where the panorama itself is the main object being inspected and modified.",
            ),
        ),
        Section(
            "3. Core Objectives",
            (
                "The design objectives are to keep the full scene visible, hide object-based editing from the primary path, preserve the generation game during loading, and support both light and dark themes without breaking the cockpit feel.",
                "A second objective is persistence. The last active section, selected project, and theme preference should survive restarts so the app feels like a native tool rather than a disposable web demo.",
            ),
        ),
        Section(
            "4. System Overview",
            (
                "The application is split into a React/Electron desktop shell and a FastAPI backend. Electron is responsible for the desktop window, preload bridge, and backend process launch, while React handles the interactive cockpit UI. The backend stores projects, batches, frames, variants, and layer state in local project directories.",
                "The main runtime path is: Electron launches the backend, the frontend loads the initial status and project list, the selected project is rendered in the 360 viewer, and user actions such as generation, variant activation, or chat messages are sent through API calls.",
            ),
        ),
        Section(
            "5. Repository Structure",
            (
                "The implementation is centered in <b>desktop/src</b> and <b>backend</b>. The desktop layer contains pages, components, and a Zustand store. The backend layer contains API routes, storage utilities, and workflow services for generation and persistence.",
            ),
        ),
    ]

    story = []
    for section in sections:
        story.extend(render_section(styles, section))

    story.append(Paragraph("5.1 Key File Map", styles["SectionTitle"]))
    data = [
        ["File / Module", "Responsibility"],
        ["desktop/src/App.tsx", "Top-level router that now resolves into the single hub screen."],
        ["desktop/src/pages/StudioHubPage.tsx", "Main cockpit composition, overlays, viewer, chat, and generation state."],
        ["desktop/src/components/PanoramaViewer.tsx", "360 panorama rendering and camera state callback."],
        ["desktop/src/components/CubeRunner.tsx", "Loading mini-game shown during generation."],
        ["desktop/src/store/useAppStore.ts", "Persisted UI state such as theme, active section, and selected project."],
        ["desktop/electron/main.cjs", "Desktop window creation, preload bridge, backend launch, and file picker IPC."],
        ["backend/api/app.py", "FastAPI endpoints for projects, chat, variants, and assets."],
        ["backend/services/storage.py", "Project metadata, frames, versions, and panorama layer persistence."],
        ["backend/services/workflow.py", "Generation workflow, variant creation, and asset processing."],
    ]
    table = Table(
        [[Paragraph(cell, styles["Small"]) for cell in row] for row in data],
        colWidths=[56 * mm, 106 * mm],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e2e8f0")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#0f172a")),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.extend([table, Spacer(1, 6)])

    more_sections = [
        Section(
            "6. Frontend Cockpit Layout",
            (
                "The remastered shell uses a full-bleed scene-first composition. The 360 viewer is treated as the base layer, with a narrow top HUD for project title, mode chips, theme toggle, and quick actions. Projects, chat, about, and generator are converted into overlay panels instead of permanent page columns.",
                "This arrangement creates a stronger sense of depth. The viewer occupies the visual center, while the overlays behave like floating glass controls. That design direction is intentionally closer to a VR game interface than a conventional website dashboard.",
            ),
        ),
        Section(
            "7. 360 Viewer and Camera Movement",
            (
                "The viewer is the primary interaction surface. It is not just a preview area; it is the environment in which the user orients themselves, inspects a project, and compares generated variants. The cockpit navigation layer should keep the user inside the scene instead of forcing them into separate pages.",
                "Camera movement is designed as keyboard-driven navigation: W, A, S, and D move forward, left, backward, and right, while Q and E move the camera down and up. This gives the user a game-like sense of control and helps presentation demos feel more immersive.",
                "The viewer also remains the anchor for variant activation and scene state. Project changes should update the panorama without breaking the user's place in the interface.",
            ),
        ),
        Section(
            "8. Project Workflow",
            (
                "A project begins with either a generated 360 scene or a user-provided reference image. The system stores the project locally and exposes it through the project list. Once selected, the project becomes the active context for the viewer, chat, and generator.",
                "Generation creates a batch of variants. When the batch is queued or running, the Cube Runner mini-game overlays the scene so the rest of the shell stays usable. Once variants are ready, the user can inspect them, choose one, and activate it as the current project state.",
            ),
        ),
        Section(
            "9. Theme System",
            (
                "The interface supports both dark and light modes, but the palette is tuned to preserve the cockpit feel in both states. The store persists the selected theme so restarting the app does not reset the user's preference.",
                "The theme system is built around shared variables and consistent panel tokens. That means the viewer chrome, cards, controls, shadows, and borders remain visually coherent whether the app is in a bright or dark configuration.",
            ),
        ),
        Section(
            "10. Chatbot and About Panels",
            (
                "Chat and about content are no longer separate destinations. They open as overlay panels so the user can ask design questions or review project information without leaving the active scene. This is important because context switching is distracting in immersive tools.",
                "The chatbot remains a support feature rather than the primary workflow. It is positioned as a design assistant for layout, materials, lighting, and prompt refinement. The about section acts as a project summary and presentation-ready explanation of the system.",
            ),
        ),
        Section(
            "11. Object Editing as Secondary Flow",
            (
                "The object-based redesign path is preserved only for compatibility. It should not appear in primary navigation because the product is now explicitly 360-first. If needed, the object editor can be exposed through an advanced drawer or secondary action inside the generator panel.",
                "This keeps the primary journey clean and makes the product easier to explain in a thesis or viva: browse projects, inspect the panorama, generate variants, and activate the best result.",
            ),
        ),
        Section(
            "12. Backend and Persistence",
            (
                "The backend uses FastAPI for HTTP endpoints and a repository-based storage model for local persistence. Project metadata, versions, frames, variants, and panorama layers are written into the project data directory so the desktop app can resume state after restarts.",
                "The Electron main process starts the backend automatically and exposes file picker helpers through IPC. This keeps the desktop experience self-contained while still allowing local asset selection and reference uploads.",
            ),
        ),
        Section(
            "13. Testing and Validation",
            (
                "A practical test plan for this project includes booting the desktop app, verifying that the shell opens directly into the cockpit, checking that the viewer stays centered, opening overlays from the same screen, triggering a generation batch, and confirming that the loading mini-game appears in place.",
                "Additional validation should check that theme preference persists, project switching does not reset the camera unexpectedly, and variant activation updates the active panorama correctly.",
            ),
        ),
        Section(
            "14. Presentation Value",
            (
                "For thesis and presentation use, the important message is that this is not a standard web application. It is a desktop design cockpit built for immersive 360 inspection, contextual generation, and fast comparison of design outcomes. The full-screen scene and floating overlays make the workflow easy to demonstrate in a room, on a projector, or in a viva setting.",
            ),
        ),
        Section(
            "15. Future Improvements",
            (
                "Future work can include smoother camera inertia, richer object selection, better session history, stronger variant analytics, and optional collaboration features. However, those additions should not compromise the main design rule: the 360 viewer remains the dominant center of the product.",
            ),
        ),
    ]

    for section in more_sections:
        story.extend(render_section(styles, section))

    return story


def render_section(styles, section: Section):
    items = [Paragraph(section.title, styles["SectionTitle"])]
    for paragraph in section.paragraphs:
        items.append(Paragraph(paragraph, styles["Body"]))
    items.append(Spacer(1, 2))
    return items


def build_references(styles):
    refs = [
        ("React", "React Documentation", "https://react.dev/"),
        ("React", "Learn React", "https://react.dev/learn"),
        ("React", "useState", "https://react.dev/reference/react/useState"),
        ("React", "useEffect", "https://react.dev/reference/react/useEffect"),
        ("React", "useMemo", "https://react.dev/reference/react/useMemo"),
        ("React Router", "React Router Home", "https://reactrouter.com/"),
        ("React Router", "Overview", "https://reactrouter.com/en/main/start/overview"),
        ("Zustand", "Introduction", "https://zustand.docs.pmnd.rs/getting-started/introduction"),
        ("Zustand", "Persist Middleware", "https://zustand.docs.pmnd.rs/middlewares/persist"),
        ("TanStack", "React Query Overview", "https://tanstack.com/query/latest/docs/framework/react/overview"),
        ("TanStack", "Mutations", "https://tanstack.com/query/latest/docs/framework/react/guides/mutations"),
        ("TanStack", "Query Invalidation", "https://tanstack.com/query/latest/docs/framework/react/guides/query-invalidation"),
        ("Vite", "Guide", "https://vite.dev/guide/"),
        ("Vite", "Build", "https://vite.dev/guide/build"),
        ("Electron", "Electron Documentation", "https://www.electronjs.org/docs/latest/"),
        ("Electron", "BrowserWindow", "https://www.electronjs.org/docs/latest/api/browser-window"),
        ("Electron", "ipcMain", "https://www.electronjs.org/docs/latest/api/ipc-main"),
        ("Electron", "Security Tutorial", "https://www.electronjs.org/docs/latest/tutorial/security"),
        ("Electron", "Preload Scripts", "https://www.electronjs.org/docs/latest/tutorial/tutorial-preload"),
        ("Electron Builder", "Electron Builder Home", "https://www.electron.build/"),
        ("TypeScript", "TypeScript Handbook", "https://www.typescriptlang.org/docs/"),
        ("Tailwind CSS", "Installation", "https://tailwindcss.com/docs/installation"),
        ("Tailwind CSS", "Dark Mode", "https://tailwindcss.com/docs/dark-mode"),
        ("Lucide", "Lucide React", "https://lucide.dev/guide/packages/lucide-react"),
        ("Photo Sphere Viewer", "Home", "https://photo-sphere-viewer.js.org/"),
        ("Konva", "Documentation", "https://konvajs.org/docs/"),
        ("Konva", "React Integration", "https://konvajs.org/docs/react/"),
        ("FastAPI", "FastAPI Documentation", "https://fastapi.tiangolo.com/"),
        ("Pydantic", "Pydantic Documentation", "https://docs.pydantic.dev/"),
        ("Python", "dataclasses", "https://docs.python.org/3/library/dataclasses.html"),
        ("Python", "pathlib", "https://docs.python.org/3/library/pathlib.html"),
        ("Python", "threading", "https://docs.python.org/3/library/threading.html"),
        ("Python", "subprocess", "https://docs.python.org/3/library/subprocess.html"),
        ("Python", "json", "https://docs.python.org/3/library/json.html"),
        ("Pillow", "Pillow Documentation", "https://pillow.readthedocs.io/"),
        ("OpenCV", "OpenCV Documentation", "https://docs.opencv.org/"),
        ("NumPy", "NumPy Documentation", "https://numpy.org/doc/"),
        ("Requests", "Requests Documentation", "https://requests.readthedocs.io/"),
        ("MDN", "FileReader", "https://developer.mozilla.org/en-US/docs/Web/API/FileReader"),
        ("MDN", "Canvas API", "https://developer.mozilla.org/en-US/docs/Web/API/Canvas_API"),
        ("MDN", "Web Storage API", "https://developer.mozilla.org/en-US/docs/Web/API/Web_Storage_API"),
        ("MDN", "CSS Custom Properties", "https://developer.mozilla.org/en-US/docs/Web/CSS/Using_CSS_custom_properties"),
        ("MDN", "Pointer Events", "https://developer.mozilla.org/en-US/docs/Web/API/Pointer_events"),
        ("Node.js", "child_process", "https://nodejs.org/api/child_process.html"),
        ("Node.js", "fs", "https://nodejs.org/api/fs.html"),
        ("Node.js", "path", "https://nodejs.org/api/path.html"),
        ("Node.js", "process", "https://nodejs.org/api/process.html"),
        ("Node.js", "events", "https://nodejs.org/api/events.html"),
        ("Milgram and Kishino", "A Taxonomy of Mixed Reality Visual Displays", "https://doi.org/10.1093/ietisy/e77-d.12.1321"),
        ("Azuma", "A Survey of Augmented Reality", "https://doi.org/10.1007/PL00013549"),
    ]

    story = []
    story.append(Paragraph("References", styles["SectionTitle"]))
    story.append(Paragraph("The list below is formatted in IEEE style and can be used as the bibliography base for a thesis or presentation deck. It mixes official documentation for the implemented stack with foundational XR and AR references.", styles["Body"]))
    story.append(Spacer(1, 4))

    rendered = []
    for idx, (author, title, url) in enumerate(refs, start=1):
        rendered.append(
            Paragraph(
                f"[{idx}] {author}, &quot;{title}.&quot; [Online]. Available: {url}. Accessed: {date.today().strftime('%b. %d, %Y')}.",
                styles["Ref"],
            )
        )

    story.extend(rendered)
    return story


def draw_footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#cbd5e1"))
    canvas.setLineWidth(0.6)
    canvas.line(doc.leftMargin, 14 * mm, A4[0] - doc.rightMargin, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawString(doc.leftMargin, 9 * mm, "AI Designer / V-Rchitect Studio")
    canvas.drawRightString(A4[0] - doc.rightMargin, 9 * mm, f"Page {canvas.getPageNumber()}")
    canvas.restoreState()


if __name__ == "__main__":
    main()
