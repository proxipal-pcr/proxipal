// ProxiPal for VS Code
// 1. Collapses code-cell inputs (not Markdown) in Jupyter notebooks.
// 2. When a workspace sets "proxipal.landingNotebook", opens the ProxiPal
//    layout: the landing notebook and landing page, the ProxiPal Python, a
//    terminal in the project with that Python active, and the AI chat.
const vscode = require('vscode');
const path = require('path');
const fs = require('fs');

const TERMINAL_NAME = 'ProxiPal';
// Notebooks can take several seconds to render while extensions load at
// startup; collapsing is idempotent, so retry at increasing delays.
const COLLAPSE_DELAYS_MS = [300, 1000, 2500, 5000];

// ---------------------------------------------------------------- code cells

function codeCellRanges(notebook) {
  const ranges = [];
  notebook.getCells().forEach((cell, i) => {
    if (cell.kind === vscode.NotebookCellKind.Code) ranges.push({ start: i, end: i + 1 });
  });
  return ranges;
}

async function applyToCodeCells(editor, command) {
  if (!editor || editor.notebook.notebookType !== 'jupyter-notebook') return;
  const ranges = codeCellRanges(editor.notebook);
  if (!ranges.length) return;
  await vscode.commands.executeCommand(command, { ranges, document: editor.notebook.uri });
}

// Notebooks already auto-collapsed this session, so switching tabs doesn't
// re-collapse cells the user has expanded.
const handled = new Set();

// Collapse a notebook's code cells once, when it is visible. A notebook that
// stays hidden throughout (e.g. opened behind the landing page) is tried
// again when it is first shown.
function collapseSoon(notebookUri) {
  const key = notebookUri.toString();
  if (handled.has(key)) return;
  handled.add(key);
  let seen = false;
  COLLAPSE_DELAYS_MS.forEach((delay, i) => {
    setTimeout(() => {
      const editor = vscode.window.visibleNotebookEditors.find((e) => e.notebook.uri.toString() === key);
      if (editor) {
        seen = true;
        applyToCodeCells(editor, 'notebook.cell.collapseCellInput').catch(() => {});
      }
      if (i === COLLAPSE_DELAYS_MS.length - 1 && !seen) handled.delete(key);
    }, delay);
  });
}

// ---------------------------------------------------------------- python

function config() {
  return vscode.workspace.getConfiguration('proxipal');
}

function workspaceFolder() {
  const folders = vscode.workspace.workspaceFolders;
  return folders && folders.length ? folders[0] : undefined;
}

// Python path the installer wrote to .vscode/settings.json, if it exists.
function configuredPython(folder) {
  const p = vscode.workspace.getConfiguration('python', folder.uri).get('defaultInterpreterPath');
  return p && p !== 'python' && fs.existsSync(p) ? p : undefined;
}

// Waits for the Python extension and, once per workspace, selects the
// configured interpreter so VS Code doesn't start without one.
async function selectPython(context, folder, pythonPath) {
  const ext = vscode.extensions.getExtension('ms-python.python');
  if (!ext) return;
  try {
    const api = await ext.activate();
    if (!api || !api.environments || context.workspaceState.get('proxipal.pythonSelected')) return;
    await api.environments.updateActiveEnvironmentPath(pythonPath, folder.uri);
    await context.workspaceState.update('proxipal.pythonSelected', true);
  } catch (err) {
    console.warn('ProxiPal: could not select the Python interpreter:', err);
  }
}

// Folder of the environment that contains pythonPath.
function envDir(pythonPath) {
  return process.platform === 'win32' ? path.dirname(pythonPath) : path.dirname(path.dirname(pythonPath));
}

// Folders that make the environment's python, pip and jupyter the default.
function envPathDirs(pythonPath) {
  const env = envDir(pythonPath);
  return process.platform === 'win32'
    ? [env, path.join(env, 'Scripts'), path.join(env, 'Library', 'bin')]
    : [path.join(env, 'bin')];
}

// Shell command that activates the environment, then clears the screen so
// the user sees a clean prompt: `conda activate` if conda is set up in the
// shell; otherwise put the environment first on PATH and show its name in
// the prompt, as conda would.
function activationCommand(pythonPath) {
  const env = envDir(pythonPath);
  const name = path.basename(env);
  if (process.platform === 'win32') {
    const q = (s) => `'${s.replace(/'/g, "''")}'`;
    const dirs = envPathDirs(pythonPath).join(';') + ';';
    return `if (Get-Command conda -ErrorAction SilentlyContinue) { conda activate ${q(env)} } ` +
      `else { $env:PATH = ${q(dirs)} + $env:PATH; ` +
      `function global:prompt { "(${name.replace(/"/g, '')}) PS $($PWD.Path)> " } }; Clear-Host`;
  }
  const q = (s) => `'${s.replace(/'/g, "'\\''")}'`;
  return `conda activate ${q(env)} 2>/dev/null || export PATH=${q(envPathDirs(pythonPath)[0])}:"$PATH"; clear`;
}

// ---------------------------------------------------------------- layout

async function openLayout(context) {
  const folder = workspaceFolder();
  const landing = config().get('landingNotebook');
  if (!folder || !landing) return;
  const root = folder.uri.fsPath;
  const pythonPath = configuredPython(folder);

  // Landing notebook in the main editor area (first, so the window isn't
  // empty while the Python extension loads).
  try {
    const uri = vscode.Uri.file(path.join(root, landing));
    const doc = await vscode.workspace.openNotebookDocument(uri);
    await vscode.window.showNotebookDocument(doc, { preview: false });
    if (config().get('collapseCodeCellsOnOpen')) collapseSoon(uri);
  } catch (err) {
    vscode.window.showWarningMessage(`ProxiPal: could not open ${landing} (${err.message || err}).`);
  }

  // Landing page as the front tab (the report notebook is one tab behind).
  // A landing notebook is run after the interpreter is selected, so its
  // widgets (e.g. the AI instructions switch) appear.
  const page = config().get('landingPage');
  const pageUri = page && fs.existsSync(path.join(root, page)) ? vscode.Uri.file(path.join(root, page)) : undefined;
  const pageIsNotebook = pageUri && page.toLowerCase().endsWith('.ipynb');
  if (pageUri) {
    try {
      if (pageIsNotebook) {
        const doc = await vscode.workspace.openNotebookDocument(pageUri);
        await vscode.window.showNotebookDocument(doc, { preview: false });
        if (config().get('collapseCodeCellsOnOpen')) collapseSoon(pageUri);
      } else {
        await vscode.commands.executeCommand('markdown.showPreview', pageUri);
      }
    } catch (err) {
      vscode.window.showWarningMessage(`ProxiPal: could not open ${page} (${err.message || err}).`);
    }
  }

  // Select the interpreter before the terminal (and any kernel) needs it.
  if (pythonPath) await selectPython(context, folder, pythonPath);

  if (pageIsNotebook && config().get('runLandingPage')) {
    try {
      await vscode.commands.executeCommand('notebook.execute', pageUri);
    } catch (_) {
      // Kernel not available yet; the page tells the user to Run All.
    }
  }

  // One terminal in the project folder, with the ProxiPal Python active.
  if (config().get('openTerminalOnStartup')) {
    let term = vscode.window.terminals.find((t) => t.name === TERMINAL_NAME);
    if (!term) {
      const cwd = path.join(root, config().get('terminalFolder') || '.');
      const options = { name: TERMINAL_NAME, cwd };
      if (process.platform === 'win32') options.shellPath = 'powershell.exe';
      // Start with the environment on PATH, so python works even before
      // the activation command below runs.
      if (pythonPath) {
        options.env = { PATH: [...envPathDirs(pythonPath), process.env.PATH || ''].join(path.delimiter) };
      }
      term = vscode.window.createTerminal(options);
    }
    // Also for a terminal VS Code restored from last session: its shell is
    // new, and re-activating an already-active environment is harmless.
    if (pythonPath) term.sendText(activationCommand(pythonPath));
    term.show(true); // keep focus on the notebook
  }

  // AI chat panel (Copilot or whichever chat the user has).
  if (config().get('openChatOnStartup')) {
    try {
      await vscode.commands.executeCommand('workbench.action.chat.open');
    } catch (_) {
      // No chat available in this VS Code; nothing to do.
    }
  }
}

// The landing page notebook is run on every open; keep its saved file free of
// outputs so it never shows as changed in git (or blocks `git pull`).
function stripLandingOutputsOnSave(e) {
  const folder = workspaceFolder();
  const page = config().get('landingPage');
  if (!folder || !page || !page.toLowerCase().endsWith('.ipynb')) return;
  if (e.notebook.uri.fsPath.toLowerCase() !== path.join(folder.uri.fsPath, page).toLowerCase()) return;
  const edits = [];
  e.notebook.getCells().forEach((cell, i) => {
    if (cell.kind === vscode.NotebookCellKind.Code && cell.outputs.length) {
      const data = new vscode.NotebookCellData(cell.kind, cell.document.getText(), cell.document.languageId);
      data.metadata = cell.metadata;
      data.outputs = [];
      edits.push(vscode.NotebookEdit.replaceCells(new vscode.NotebookRange(i, i + 1), [data]));
    }
  });
  if (edits.length) {
    const we = new vscode.WorkspaceEdit();
    we.set(e.notebook.uri, edits);
    e.waitUntil(Promise.resolve(we));
  }
}

// ---------------------------------------------------------------- activation

function activate(context) {
  if (vscode.workspace.onWillSaveNotebookDocument) {
    context.subscriptions.push(vscode.workspace.onWillSaveNotebookDocument(stripLandingOutputsOnSave));
  }
  const autoCollapse = (editors) => {
    if (!config().get('collapseCodeCellsOnOpen')) return;
    for (const editor of editors) {
      if (editor.notebook.notebookType === 'jupyter-notebook') collapseSoon(editor.notebook.uri);
    }
  };

  context.subscriptions.push(
    vscode.commands.registerCommand('proxipal.collapseCodeCells', () =>
      applyToCodeCells(vscode.window.activeNotebookEditor, 'notebook.cell.collapseCellInput')),
    vscode.commands.registerCommand('proxipal.expandCodeCells', () =>
      applyToCodeCells(vscode.window.activeNotebookEditor, 'notebook.cell.expandCellInput')),
    vscode.commands.registerCommand('proxipal.openLayout', () => openLayout(context)),
    vscode.window.onDidChangeVisibleNotebookEditors(autoCollapse),
    vscode.workspace.onDidCloseNotebookDocument((nb) => handled.delete(nb.uri.toString()))
  );

  autoCollapse(vscode.window.visibleNotebookEditors);
  openLayout(context);
}

function deactivate() {}

module.exports = { activate, deactivate };
