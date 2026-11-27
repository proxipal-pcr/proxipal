// ProxiPal for VS Code
// 1. Collapses code-cell inputs (not Markdown) in Jupyter notebooks.
// 2. When a workspace sets "proxipal.landingNotebook", opens the ProxiPal
//    layout: landing notebook, a terminal in the project, and the AI chat.
const vscode = require('vscode');
const path = require('path');

const TERMINAL_NAME = 'ProxiPal';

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

// ---------------------------------------------------------------- layout

function config() {
  return vscode.workspace.getConfiguration('proxipal');
}

function workspaceRoot() {
  const folders = vscode.workspace.workspaceFolders;
  return folders && folders.length ? folders[0].uri.fsPath : undefined;
}

async function openLayout() {
  const root = workspaceRoot();
  const landing = config().get('landingNotebook');
  if (!root || !landing) return;

  // Landing notebook in the main editor area.
  try {
    const uri = vscode.Uri.file(path.join(root, landing));
    const doc = await vscode.workspace.openNotebookDocument(uri);
    await vscode.window.showNotebookDocument(doc, { preview: false });
  } catch (err) {
    vscode.window.showWarningMessage(`ProxiPal: could not open ${landing} (${err.message || err}).`);
  }

  // One terminal in the project folder (the Python extension activates the
  // selected environment in new terminals).
  if (config().get('openTerminalOnStartup')) {
    let term = vscode.window.terminals.find((t) => t.name === TERMINAL_NAME);
    if (!term) {
      const cwd = path.join(root, config().get('terminalFolder') || '.');
      term = vscode.window.createTerminal({ name: TERMINAL_NAME, cwd });
    }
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

// ---------------------------------------------------------------- activation

function activate(context) {
  // Notebooks already auto-collapsed this session, so switching tabs
  // doesn't undo cells the user has expanded.
  const handled = new Set();

  const autoCollapse = (editors) => {
    if (!config().get('collapseCodeCellsOnOpen')) return;
    for (const editor of editors) {
      const key = editor.notebook.uri.toString();
      if (handled.has(key) || editor.notebook.notebookType !== 'jupyter-notebook') continue;
      handled.add(key);
      // Short delay so the notebook view has rendered before collapsing.
      setTimeout(() => applyToCodeCells(editor, 'notebook.cell.collapseCellInput'), 300);
    }
  };

  context.subscriptions.push(
    vscode.commands.registerCommand('proxipal.collapseCodeCells', () =>
      applyToCodeCells(vscode.window.activeNotebookEditor, 'notebook.cell.collapseCellInput')),
    vscode.commands.registerCommand('proxipal.expandCodeCells', () =>
      applyToCodeCells(vscode.window.activeNotebookEditor, 'notebook.cell.expandCellInput')),
    vscode.commands.registerCommand('proxipal.openLayout', openLayout),
    vscode.window.onDidChangeVisibleNotebookEditors(autoCollapse),
    vscode.workspace.onDidCloseNotebookDocument((nb) => handled.delete(nb.uri.toString()))
  );

  autoCollapse(vscode.window.visibleNotebookEditors);
  openLayout();
}

function deactivate() {}

module.exports = { activate, deactivate };
