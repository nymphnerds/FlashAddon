# Gemini Flash Tools

Standalone Blender addon for the Gemini Flash and OpenRouter portion of the Nymphs workflow.

What it includes:

- Gemini Flash image generation
- optional guide-image editing
- character part planning
- character part extraction
- local output and metadata saving

What it does not include:

- Nymphs server controls
- Z-Image
- TRELLIS
- WSL/runtime launch management

## Install

1. In Blender, open `Edit > Preferences > Add-ons`.
2. Click `Install...`.
3. Pick the `gemini_flash_tools` folder or zip this repo and install the zip.
4. Enable `Gemini Flash Tools`.

The panel appears in:

- `View3D > Sidebar > Gemini Flash`

## Requirements

- Blender 4.2+
- Blender online access enabled
- OpenRouter API key with access to Gemini image models

You can paste the API key into the addon UI, or set:

- `OPENROUTER_API_KEY`

## Repo Layout

- `gemini_flash_tools/__init__.py`: Blender addon package

