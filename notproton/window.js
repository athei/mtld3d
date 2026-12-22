// The window of the update script's buttons, one for the whole run.
//
//   osascript -l JavaScript window.js <folder> <front>
//
// update.sh starts it, writes what to show into <folder>/state, and goes on
// for as long as this process runs. The state is two lines, a kind out of
// BUTTONS and the text, which is only ever shown. "Install" creates
// <folder>/install; every other button, Escape and the close button end this
// process, and so does the end of update.sh. A second click creates <front>,
// which brings the window to the front. <folder> goes away with the window.

ObjC.import('AppKit');
ObjC.bindFunction('getppid', ['int', []]);

const BUTTONS = {
    busy: ['Cancel'],
    ask: ['Install', 'Not now'],
    done: ['OK'],
};
const WIDTH = 420;
const HEIGHT = 128;
const MARGIN = 20;
const BUTTON_WIDTH = 96;
const POLL_SECONDS = 0.05;
const ANSWER_SECONDS = 300;
const ESCAPE = 53;
// Every event with a type below 32, which is all that NSWindow handles here.
// NSEventMaskAny does not fit a JavaScript number and arrives as a mask that
// lets nothing through.
const EVENTS = 0xffffffff;

function run([folder, front]) {
    const app = $.NSApplication.sharedApplication;
    app.setActivationPolicy($.NSApplicationActivationPolicyAccessory);
    app.finishLaunching;

    const files = $.NSFileManager.defaultManager;
    const parent = $.getppid();
    const panel = makePanel();
    const text = makeText(panel);
    const bar = makeBar(panel);
    const target = makeTarget(() => files.createFileAtPathContentsAttributes(`${folder}/install`, $(), $()));

    let shown = '';
    let buttons = [];
    let deadline = Infinity;
    const update = () => {
        const state = read(`${folder}/state`);
        if (state === shown) return;
        shown = state;
        const [kind, message] = state.split('\n');
        text.stringValue = message;
        bar.hidden = kind !== 'busy';
        buttons.forEach(button => button.removeFromSuperview);
        buttons = BUTTONS[kind].map((title, index) => makeButton(panel, target, title, index));
        deadline = kind === 'busy' ? Infinity : Date.now() + ANSWER_SECONDS * 1000;
    };
    const raise = () => {
        app.activateIgnoringOtherApps(true);
        panel.makeKeyAndOrderFront($());
    };

    update();
    raise();
    while (panel.isVisible && $.getppid() === parent && parent !== 1 && Date.now() < deadline) {
        const until = $.NSDate.dateWithTimeIntervalSinceNow(POLL_SECONDS);
        const event = app.nextEventMatchingMaskUntilDateInModeDequeue(
            EVENTS, until, $.NSDefaultRunLoopMode, true);
        if (!event.isNil()) {
            if (event.type === $.NSEventTypeKeyDown && event.keyCode === ESCAPE) break;
            app.sendEvent(event);
        }
        update();
        if (files.removeItemAtPathError(front, $())) raise();
    }
    files.removeItemAtPathError(folder, $());
}

function read(path) {
    return $.NSString.stringWithContentsOfFileEncodingError(path, $.NSUTF8StringEncoding, $()).js;
}

// Above the windows of other apps, and in the space of a full-screen one.
function makePanel() {
    const panel = $.NSPanel.alloc.initWithContentRectStyleMaskBackingDefer(
        $.NSMakeRect(0, 0, WIDTH, HEIGHT),
        $.NSWindowStyleMaskTitled | $.NSWindowStyleMaskClosable | $.NSWindowStyleMaskNonactivatingPanel,
        $.NSBackingStoreBuffered, false);
    panel.title = 'mtld3d';
    panel.releasedWhenClosed = false;
    panel.hidesOnDeactivate = false;
    panel.level = $.NSFloatingWindowLevel;
    panel.collectionBehavior =
        $.NSWindowCollectionBehaviorMoveToActiveSpace | $.NSWindowCollectionBehaviorFullScreenAuxiliary;
    panel.center;
    return panel;
}

function makeText(panel) {
    const text = $.NSTextField.wrappingLabelWithString('');
    text.frame = $.NSMakeRect(MARGIN, 60, WIDTH - 2 * MARGIN, 52);
    text.selectable = false;
    panel.contentView.addSubview(text);
    return text;
}

function makeBar(panel) {
    const bar = $.NSProgressIndicator.alloc.initWithFrame(
        $.NSMakeRect(MARGIN, 58, WIDTH - 2 * MARGIN, 20));
    bar.style = $.NSProgressIndicatorStyleBar;
    bar.indeterminate = true;
    bar.startAnimation($());
    panel.contentView.addSubview(bar);
    return bar;
}

// Buttons go from the right to the left. Return presses the first one, unless
// it is "Cancel".
function makeButton(panel, target, title, index) {
    const install = title === 'Install';
    const button = $.NSButton.buttonWithTitleTargetAction(
        title, install ? target : panel, install ? 'install:' : 'close');
    button.frame = $.NSMakeRect(WIDTH - MARGIN - BUTTON_WIDTH - index * (BUTTON_WIDTH + 8), 14, BUTTON_WIDTH, 32);
    if (index === 0 && title !== 'Cancel') button.keyEquivalent = '\r';
    panel.contentView.addSubview(button);
    return button;
}

function makeTarget(install) {
    ObjC.registerSubclass({
        name: 'Mtld3dTarget',
        methods: { 'install:': { types: ['void', ['id']], implementation: install } },
    });
    return $.Mtld3dTarget.alloc.init;
}
