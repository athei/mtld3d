//! Pure parts of building shader libraries and render pipelines off the encoder thread.
//!
//! The encoder hands a library or pipeline it has never built to a pool of
//! worker threads and keeps encoding. A draw that needs a build still in
//! flight is either left out of the frame or waited for, and the choice
//! turns on whether leaving it out can lose content for good. This module
//! holds the logic that choice and the queue rest on, without the threads:
//! the job tickets, the two-lane queue, the record of which attachments
//! recent frames cleared, the skip predicate, and the records of the draws
//! whose pipeline is bound as a placeholder until their submission waits
//! for it. [`bodies`] holds the table that builds each shader body once.

use std::collections::VecDeque;

use mtld3d_shared::{MetalHandle, mtl_handle::MTLTextureKind};
use rustc_hash::FxHashMap;

use crate::passes::PassState;

pub mod bodies;

/// Presented frames a texture stays marked as feeding kept content after its last such read.
///
/// A read into kept content that happens every few frames or less (a
/// periodic impostor or environment-map refresh) must not lose its mark
/// between reads, so the mark outlasts many frames; a target that fed kept
/// content once waits for its builds rather than skip them for a long
/// while after, and forever while it keeps feeding. Ten seconds at 60 Hz.
pub const FEED_MEMORY_FRAMES: u64 = 600;

/// The bit a placeholder pipeline bind carries in its handle, and no real handle can.
///
/// A real pipeline handle is a user-space address, below 2^47 on every
/// macOS host, so its top bit is always clear.
const PENDING_PIPELINE_BIT: u64 = 1 << 63;

/// Identity of one queued build, unique within the encoder that queued it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct JobTicket(u64);

/// Hands out the tickets of one encoder's builds.
pub struct TicketSource {
    next: u64,
}

impl Default for TicketSource {
    fn default() -> Self {
        Self::new()
    }
}

impl TicketSource {
    #[must_use]
    pub const fn new() -> Self {
        Self { next: 1 }
    }

    /// A ticket no earlier call returned.
    pub const fn issue(&mut self) -> JobTicket {
        let ticket = JobTicket(self.next);
        self.next = self.next.wrapping_add(1);
        ticket
    }
}

/// The jobs no worker has started yet, urgent ones first, then pipelines, then the rest.
///
/// The urgent lane holds the jobs a draw the encoder is waiting on needs.
/// The pipeline lane holds the pipelines nothing waits for yet: a pipeline
/// is queued only once both its libraries are built, it builds in a few
/// milliseconds, and every draw that needs it is otherwise ready, so it goes
/// ahead of the libraries, which take tens of milliseconds each and whose
/// draws also wait for a pipeline after them. The normal lane holds every
/// other job nothing waits for. Each lane is first in, first out. A job
/// leaves the lanes exactly once: a worker pops it, or the encoder steals it
/// to run on its own thread. So a ticket that is no longer here names a job
/// that is running or has finished.
pub struct CompileLanes<J> {
    urgent: VecDeque<(JobTicket, J)>,
    pipelines: VecDeque<(JobTicket, J)>,
    normal: VecDeque<(JobTicket, J)>,
}

impl<J> Default for CompileLanes<J> {
    fn default() -> Self {
        Self::new()
    }
}

impl<J> CompileLanes<J> {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            urgent: VecDeque::new(),
            pipelines: VecDeque::new(),
            normal: VecDeque::new(),
        }
    }

    /// Queue `job` behind the others nothing waits for.
    pub fn push_normal(&mut self, ticket: JobTicket, job: J) {
        self.normal.push_back((ticket, job));
    }

    /// Queue the pipeline `job` behind the other pipelines, ahead of every normal job.
    ///
    /// For a pipeline whose libraries are built and that nothing waits for
    /// yet; see [`CompileLanes`].
    pub fn push_pipeline(&mut self, ticket: JobTicket, job: J) {
        self.pipelines.push_back((ticket, job));
    }

    /// The next job to start: the oldest urgent one, else the oldest pipeline, else any other.
    pub fn pop(&mut self) -> Option<(JobTicket, J)> {
        self.urgent
            .pop_front()
            .or_else(|| self.pipelines.pop_front())
            .or_else(|| self.normal.pop_front())
    }

    /// Move the unstarted job `ticket` to the back of the urgent lane.
    ///
    /// Answers whether the job is now waiting in the urgent lane, which it
    /// also is when it was there already. `false` means no worker is going
    /// to start it from here: it is running or finished.
    pub fn promote(&mut self, ticket: JobTicket) -> bool {
        if self.urgent.iter().any(|(queued, _)| *queued == ticket) {
            return true;
        }
        for lane in [&mut self.pipelines, &mut self.normal] {
            if let Some(position) = lane.iter().position(|(queued, _)| *queued == ticket) {
                if let Some(entry) = lane.remove(position) {
                    self.urgent.push_back(entry);
                }
                return true;
            }
        }
        false
    }

    /// Take the unstarted urgent job `ticket`, so its caller can run it instead of a worker.
    ///
    /// `idle` workers are waiting for a job, and each takes the oldest
    /// urgent one as soon as it runs, so the `idle` oldest urgent jobs are
    /// left to them: the caller building one of those would only run it
    /// in series with a worker that could have built it beside the caller.
    pub fn steal(&mut self, ticket: JobTicket, idle: usize) -> Option<J> {
        let position = self
            .urgent
            .iter()
            .position(|(queued, _)| *queued == ticket)?;
        if position < idle {
            return None;
        }
        self.urgent.remove(position).map(|(_, job)| job)
    }

    /// Take the oldest unstarted urgent job no idle worker is about to take.
    ///
    /// The `idle` oldest are left to the idle workers, as for [`Self::steal`].
    pub fn steal_urgent(&mut self, idle: usize) -> Option<(JobTicket, J)> {
        self.urgent.remove(idle)
    }

    /// How many jobs wait in all lanes together.
    #[must_use]
    pub fn len(&self) -> usize {
        self.urgent.len() + self.pipelines.len() + self.normal.len()
    }

    /// Whether no job waits in any lane.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.urgent.is_empty() && self.pipelines.is_empty() && self.normal.is_empty()
    }
}

bitflags::bitflags! {
    /// The planes of one attachment a clear reached.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ClearPlanes: u8 {
        /// A colour target.
        const COLOR = 1 << 0;
        /// The depth plane of a depth-stencil attachment.
        const DEPTH = 1 << 1;
        /// The stencil plane of a depth-stencil attachment, tracked apart from its depth.
        const STENCIL = 1 << 2;
    }
}

/// Whether a draw whose library or pipeline is still building may be left out of this frame.
///
/// Leaving a draw out is safe only when every attachment its result lands
/// in, or that later draws read it back through, is rebuilt from scratch
/// every frame and read only by work rebuilt every frame, so the frame after
/// the build lands shows the draw. Each argument answers that for one
/// attachment plane: `color` for every colour target the pass attaches (a
/// draw that writes only depth still shapes what a later depth-tested draw
/// writes into them), `depth` and `stencil` for the planes the draw tests or
/// writes, `None` for a plane it leaves alone. A target cleared once and
/// drawn once, at load, is exactly the one a skip would lose for good, so a
/// clear in this frame alone does not qualify; see
/// [`ClearHistory::regenerated`] and [`ClearHistory::feeds_persistent`].
#[must_use]
pub fn may_skip_draw(color: &[bool], depth: Option<bool>, stencil: Option<bool>) -> bool {
    color.iter().all(|&rebuilt| rebuilt)
        && depth.is_none_or(|rebuilt| rebuilt)
        && stencil.is_none_or(|rebuilt| rebuilt)
}

/// Per texture, the recent frames that cleared its planes, and whether it feeds kept content.
///
/// Keyed by the texture's identity handle. Each texture keeps, per subresource
/// (slice in the low half, level in the high half for colour, the level for
/// depth and stencil) and plane, the index of the last frame a whole clear
/// reached it and of the frame before that, which is all "cleared this frame
/// and the one before" needs; a clear of one face, level or plane says nothing
/// about another. It also keeps the last frame its content was read into
/// something kept (a copy out of it into a kept target, a pass into a kept
/// target sampling it), which holds for [`FEED_MEMORY_FRAMES`] after it. A
/// texture neither cleared in the current or the previous frame nor read that
/// way within that span is dropped when the next frame begins, so the map holds
/// only what was touched recently. Texture handles are addresses Metal hands
/// out again, so a texture that is destroyed is forgotten ([`Self::forget`])
/// before its address can name another.
///
/// A swap chain that flips draws into each of its buffers once every turn
/// of the chain, so for a back buffer "the frame before" is the last frame
/// it was the back buffer, its previous turn ([`Self::previous_turn`]).
pub struct ClearHistory {
    /// Index of the current presented frame; starts at 1, so 0 means "never".
    frame: u64,
    textures: FxHashMap<MetalHandle<MTLTextureKind>, TextureHistory>,
    /// The frames the most recent back-buffer textures were the back buffer.
    back_buffers: [BackBufferTurns; BACK_BUFFER_TURN_SLOTS],
    /// This frame's back buffer and its previous turn, 0 on its first.
    this_turn: (MetalHandle<MTLTextureKind>, u64),
}

/// How many back-buffer textures [`ClearHistory`] follows the turns of.
///
/// One more than the longest swap chain, `D3DPRESENT_BACK_BUFFERS_MAX_EX`
/// back buffers and a front buffer, so every buffer of a chain keeps its
/// slot through a whole turn of the chain.
const BACK_BUFFER_TURN_SLOTS: usize = 32;

/// The last two frames one texture was the frame's back buffer.
struct BackBufferTurns {
    texture: MetalHandle<MTLTextureKind>,
    /// The latest frame it was the back buffer; 0 for an empty slot.
    last: u64,
    /// The frame it was the back buffer before `last`; 0 for never.
    before: u64,
}

impl BackBufferTurns {
    const EMPTY: Self = Self {
        texture: MetalHandle::NULL,
        last: 0,
        before: 0,
    };
}

#[derive(Default)]
struct TextureHistory {
    /// `(subresource, plane bit, record)` per plane a recent clear reached.
    clears: Vec<(u32, u8, ClearRecord)>,
    /// Last frame the texture's content was read into kept content; 0 for never.
    fed_kept: u64,
}

struct ClearRecord {
    last: u64,
    before: u64,
}

impl Default for ClearHistory {
    fn default() -> Self {
        Self::new()
    }
}

impl ClearHistory {
    #[must_use]
    pub fn new() -> Self {
        Self {
            frame: 1,
            textures: FxHashMap::default(),
            back_buffers: [BackBufferTurns::EMPTY; BACK_BUFFER_TURN_SLOTS],
            this_turn: (MetalHandle::NULL, 0),
        }
    }

    /// Whether any texture has a recent clear or read on record.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }

    /// Start the next presented frame, which draws into `back_buffer`.
    ///
    /// Forgets the clears no frame since the texture's previous turn made (a
    /// back buffer waiting for its next turn keeps those since its last), and
    /// the textures left with no clear and no recent read. A mid-frame
    /// flush is not a new frame: the application's frame goes on, and so do
    /// its clears.
    pub fn begin_frame(&mut self, back_buffer: MetalHandle<MTLTextureKind>) {
        self.frame += 1;
        self.note_turn(back_buffer);
        let frame = self.frame;
        let this_turn = self.this_turn;
        let slots = &self.back_buffers;
        self.textures.retain(|&texture, history| {
            let since = retained_since(slots, this_turn, frame, texture);
            history.clears.retain(|(_, _, record)| record.last >= since);
            !history.clears.is_empty() || history.fed_within(frame)
        });
    }

    /// Record that `back_buffer` is the current frame's back buffer.
    ///
    /// The slot that names it moves on a turn; otherwise the slot whose last
    /// turn is oldest takes it. A null texture is ignored and leaves the
    /// frame with no back buffer of its own.
    fn note_turn(&mut self, back_buffer: MetalHandle<MTLTextureKind>) {
        self.this_turn = (MetalHandle::NULL, 0);
        if back_buffer.is_null() {
            return;
        }
        let frame = self.frame;
        let slots = &mut self.back_buffers;
        let index = slots
            .iter()
            .position(|turns| turns.texture == back_buffer)
            .unwrap_or_else(|| {
                let oldest = slots
                    .iter()
                    .enumerate()
                    .min_by_key(|(_, turns)| turns.last)
                    .map_or(0, |(index, _)| index);
                slots[oldest] = BackBufferTurns {
                    texture: back_buffer,
                    ..BackBufferTurns::EMPTY
                };
                oldest
            });
        let slot = &mut slots[index];
        slot.before = slot.last;
        slot.last = frame;
        self.this_turn = (back_buffer, slot.before);
    }

    /// The frame that counts as "the frame before" this one for `texture`.
    ///
    /// For this frame's back buffer, the last frame it was the back buffer
    /// before this one; for any other texture, and for a back buffer on its
    /// first turn, the previous frame. A back buffer that is the back buffer
    /// every frame therefore answers the previous frame too.
    #[must_use]
    pub fn previous_turn(&self, texture: MetalHandle<MTLTextureKind>) -> u64 {
        previous_turn(self.this_turn, self.frame, texture)
    }

    /// Remember that `planes` of `texture` at `subresource` were cleared whole this frame.
    ///
    /// A null texture is ignored.
    pub fn record(
        &mut self,
        texture: MetalHandle<MTLTextureKind>,
        subresource: u32,
        planes: ClearPlanes,
    ) {
        if texture.is_null() {
            return;
        }
        let frame = self.frame;
        let history = self.textures.entry(texture).or_default();
        for plane in planes.iter() {
            let bit = plane.bits();
            let position = history
                .clears
                .iter()
                .position(|(sub, plane, _)| *sub == subresource && *plane == bit);
            let index = position.unwrap_or_else(|| {
                history
                    .clears
                    .push((subresource, bit, ClearRecord { last: 0, before: 0 }));
                history.clears.len() - 1
            });
            let record = &mut history.clears[index].2;
            if record.last != frame {
                record.before = record.last;
                record.last = frame;
            }
        }
    }

    /// Whether `plane` of `texture` at `subresource` was cleared whole in this frame and the last.
    ///
    /// Two consecutive frames are the evidence that the application rebuilds
    /// the attachment every frame: a clear in this frame alone is just as
    /// likely to open a one-off render whose draw a skip would lose.
    #[must_use]
    pub fn regenerated(
        &self,
        texture: MetalHandle<MTLTextureKind>,
        subresource: u32,
        plane: ClearPlanes,
    ) -> bool {
        let Some(history) = self.textures.get(&texture) else {
            return false;
        };
        history
            .clears
            .iter()
            .find(|(sub, bit, _)| *sub == subresource && *bit == plane.bits())
            .is_some_and(|(_, _, record)| {
                record.last == self.frame
                    && record.before != 0
                    && record.before == self.previous_turn(texture)
            })
    }

    /// Whether `texture` has a recent clear on record, so a draw into it could ever be skipped.
    #[must_use]
    pub fn tracks(&self, texture: MetalHandle<MTLTextureKind>) -> bool {
        self.textures
            .get(&texture)
            .is_some_and(|history| !history.clears.is_empty())
    }

    /// Remember that `texture`'s content was just read into something kept.
    ///
    /// A `StretchRect` out of it into a target that is not rebuilt every
    /// frame, or a pass into such a target sampling it. A draw left out of
    /// `texture` would then be baked into that kept content, so none is for
    /// the next [`FEED_MEMORY_FRAMES`]. Answers whether the texture was not
    /// marked before, so a caller propagating marks knows when to stop. A
    /// null texture is ignored.
    pub fn mark_feeds_persistent(&mut self, texture: MetalHandle<MTLTextureKind>) -> bool {
        if texture.is_null() {
            return false;
        }
        let frame = self.frame;
        let history = self.textures.entry(texture).or_default();
        let newly = !history.fed_within(frame);
        history.fed_kept = frame;
        newly
    }

    /// Whether `texture`'s content was read into kept content in the last [`FEED_MEMORY_FRAMES`].
    #[must_use]
    pub fn feeds_persistent(&self, texture: MetalHandle<MTLTextureKind>) -> bool {
        self.textures
            .get(&texture)
            .is_some_and(|history| history.fed_within(self.frame))
    }

    /// Forget everything about `texture`, which is being destroyed.
    ///
    /// Its address can name the next texture Metal creates, which must not
    /// inherit this one's clears.
    pub fn forget(&mut self, texture: MetalHandle<MTLTextureKind>) {
        self.textures.remove(&texture);
        for turns in &mut self.back_buffers {
            if turns.texture == texture {
                *turns = BackBufferTurns::EMPTY;
            }
        }
        if self.this_turn.0 == texture {
            self.this_turn = (MetalHandle::NULL, 0);
        }
    }

    /// Forget every texture, at a device `Reset`.
    ///
    /// A `Reset` recreates the implicit surfaces and ends the application's
    /// frame without a `Present`, so no clear before it vouches for a frame
    /// after it.
    pub fn clear(&mut self) {
        self.textures.clear();
        self.back_buffers = [BackBufferTurns::EMPTY; BACK_BUFFER_TURN_SLOTS];
        self.this_turn = (MetalHandle::NULL, 0);
    }
}

/// The oldest frame whose clears of `texture` [`ClearHistory::begin_frame`] keeps.
///
/// This frame's back buffer keeps the clears since its previous turn. A
/// back buffer waiting for its next turn keeps the ones since its last, which
/// that turn asks for. Any other texture keeps the previous frame's.
fn retained_since(
    slots: &[BackBufferTurns; BACK_BUFFER_TURN_SLOTS],
    this_turn: (MetalHandle<MTLTextureKind>, u64),
    frame: u64,
    texture: MetalHandle<MTLTextureKind>,
) -> u64 {
    if texture == this_turn.0 {
        return previous_turn(this_turn, frame, texture);
    }
    slots
        .iter()
        .find(|turns| turns.texture == texture && turns.last != 0)
        .map_or(frame - 1, |turns| turns.last.min(frame - 1))
}

/// [`ClearHistory::previous_turn`] at `frame`.
///
/// `this_turn` is the frame's back buffer and that back buffer's previous turn.
fn previous_turn(
    this_turn: (MetalHandle<MTLTextureKind>, u64),
    frame: u64,
    texture: MetalHandle<MTLTextureKind>,
) -> u64 {
    let (back_buffer, before) = this_turn;
    if texture == back_buffer && before != 0 {
        before
    } else {
        frame - 1
    }
}

impl TextureHistory {
    /// Whether a read into kept content happened within [`FEED_MEMORY_FRAMES`] of `frame`.
    const fn fed_within(&self, frame: u64) -> bool {
        self.fed_kept != 0 && self.fed_kept + FEED_MEMORY_FRAMES >= frame
    }
}

/// Mark every recently cleared texture a kept pass of this submission sampled.
///
/// `passes` holds the submission's passes and the texture binds recorded
/// with them ([`PassState::pass_reads`]), judged before any pass rule
/// removes or merges a pass. A pass is kept when a colour target it
/// attaches, its depth plane, or a stencil plane it writes is not rebuilt
/// every frame, which includes a target already marked as feeding kept
/// content; each texture it sampled that has a recent clear (no other can
/// ever have a draw left out of it) is marked. Marking a texture can make a
/// pass that writes into it kept, so the walk repeats until nothing new is
/// marked, and a chain of scratch targets that sample each other into a
/// kept one is marked whole in the submission that reads it. A link of the
/// chain made by a `StretchRect` is judged when the copy runs, against what
/// is marked by then, and a link across a mid-frame flush is judged in the
/// later submission, so each such link can leave one more frame unprotected.
pub fn mark_kept_reads(passes: &PassState, history: &mut ClearHistory) {
    let reads = passes.pass_reads();
    if reads.is_empty() || history.is_empty() {
        return;
    }
    // Each round that marks something marks at least one more texture, so
    // the reads bound the rounds.
    for _ in 0..=reads.len() {
        let mut marked = false;
        let mut verdict: Option<(usize, bool)> = None;
        for &(pass, texture) in reads {
            if !history.tracks(texture) {
                continue;
            }
            let kept = match verdict {
                Some((judged, kept)) if judged == pass => kept,
                _ => {
                    let kept = pass_is_kept(passes, history, pass);
                    verdict = Some((pass, kept));
                    kept
                }
            };
            if kept {
                marked |= history.mark_feeds_persistent(texture);
            }
        }
        if !marked {
            break;
        }
    }
}

/// Whether recorded pass `index` writes into a target that is not rebuilt every frame.
///
/// A pass that cannot be found is kept: answering rebuilt for it would let
/// what it read lose its draws.
fn pass_is_kept(passes: &PassState, history: &ClearHistory, index: usize) -> bool {
    let Some(pass) = passes.pass_of_read(index) else {
        return true;
    };
    let color_rebuilt = |texture: MetalHandle<MTLTextureKind>, subresource: u32| {
        (passes.is_discarded_back_buffer(texture)
            || history.regenerated(texture, subresource, ClearPlanes::COLOR))
            && !history.feeds_persistent(texture)
    };
    let rt0 = pass.color_texture();
    if !rt0.is_null() && !color_rebuilt(rt0, pass.color_slice() | (pass.color_level() << 16)) {
        return true;
    }
    let extra_kept = pass
        .extra_color()
        .iter()
        .filter(|attachment| attachment.is_bound())
        .any(|attachment| {
            !color_rebuilt(
                attachment.texture(),
                attachment.slice() | (attachment.level() << 16),
            )
        });
    let depth = pass.depth_texture();
    let depth_rebuilt = depth.is_null()
        || (history.regenerated(depth, pass.depth_level(), ClearPlanes::DEPTH)
            && !history.feeds_persistent(depth));
    let stencil_rebuilt = depth.is_null()
        || !pass.writes_stencil()
        || (history.regenerated(depth, pass.depth_level(), ClearPlanes::STENCIL)
            && !history.feeds_persistent(depth));
    extra_kept || !depth_rebuilt || !stencil_rebuilt
}

/// What resolving a library or pipeline for a draw found.
pub enum Resolution<H> {
    /// Built, with these handles.
    Ready(H),
    /// Queued or building under this ticket.
    Pending(JobTicket),
    /// The build failed; the draw is dropped.
    Failed,
}

/// A draw's pipeline that is still building, bound as a placeholder until its submission.
///
/// Names one record of a [`DeferredPipelines`], valid only within the
/// submission that made it. The draw's `SetRenderPipelineState` carries
/// [`Self::placeholder`] in place of a handle, and the submission rewrites
/// it to the real handle, or removes it and the draws bound under it,
/// before any pass rule reads the commands.
pub struct DeferredPipelineId(u32);

impl DeferredPipelineId {
    /// The value the placeholder `SetRenderPipelineState` carries in place of a handle.
    #[must_use]
    pub const fn placeholder(&self) -> u64 {
        PENDING_PIPELINE_BIT | self.0 as u64
    }

    /// The record a pipeline bind names, `None` for a real handle.
    #[must_use]
    pub fn from_placeholder(raw: u64) -> Option<Self> {
        if raw & PENDING_PIPELINE_BIT == 0 {
            return None;
        }
        u32::try_from(raw & !PENDING_PIPELINE_BIT).ok().map(Self)
    }

    /// Whether a pipeline bind carries a placeholder rather than a handle.
    #[must_use]
    pub const fn is_placeholder(raw: u64) -> bool {
        raw & PENDING_PIPELINE_BIT != 0
    }
}

/// One shader stage's library as a deferred draw knows it.
#[derive(PartialEq, Eq, Debug)]
pub enum LibrarySlot<F> {
    /// Built, with this function.
    Ready(F),
    /// Queued or building under this ticket.
    Pending(JobTicket),
}

/// How far a deferred draw's pipeline has come.
#[derive(PartialEq, Eq, Debug)]
pub enum DeferredState<F, P> {
    /// At least one of the two libraries is still building.
    Libraries {
        vs: LibrarySlot<F>,
        ps: LibrarySlot<F>,
    },
    /// Both libraries are built and the pipeline builds under this ticket.
    Pipeline(JobTicket),
    /// Built, with this pipeline.
    Ready(P),
    /// A library or the pipeline failed to build; the draw is removed.
    Failed,
}

/// The draws of one submission whose pipeline was bound as a placeholder.
///
/// `F` is a library's function, `P` a pipeline, and `R` what the caller
/// needs to build the pipeline once both libraries are in. Each record
/// moves from [`DeferredState::Libraries`] through
/// [`DeferredState::Pipeline`] to [`DeferredState::Ready`] or
/// [`DeferredState::Failed`] as the builds it names land; the submission
/// waits for [`Self::pending_tickets`] until none is left, reads each
/// record's answer, and clears them all, so no record outlives it.
pub struct DeferredPipelines<F, P, R> {
    records: Vec<(DeferredState<F, P>, R)>,
}

impl<F, P, R> Default for DeferredPipelines<F, P, R> {
    fn default() -> Self {
        Self::new()
    }
}

impl<F, P, R> DeferredPipelines<F, P, R> {
    /// No deferred draw yet.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    /// Whether no draw of this submission is deferred.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Forget every record, once the submission's placeholders are resolved.
    pub fn clear(&mut self) {
        self.records.clear();
    }
}

impl<F: Copy + PartialEq, P: Copy + PartialEq, R> DeferredPipelines<F, P, R> {
    /// Record a deferred draw and answer the id its placeholder names.
    ///
    /// The previous record serves again when it is in `state` and
    /// `same_template` accepts its template, so a run of identical draws
    /// shares one id, and the bind dedup emits one placeholder for all of
    /// them. `template` builds the record otherwise.
    pub fn defer(
        &mut self,
        state: DeferredState<F, P>,
        same_template: impl FnOnce(&R) -> bool,
        template: impl FnOnce() -> R,
    ) -> DeferredPipelineId {
        if let Some(last) = self.records.len().checked_sub(1) {
            let (last_state, last_template) = &self.records[last];
            if *last_state == state && same_template(last_template) {
                return Self::id(last);
            }
        }
        self.records.push((state, template()));
        Self::id(self.records.len() - 1)
    }

    fn id(index: usize) -> DeferredPipelineId {
        DeferredPipelineId(u32::try_from(index).expect("deferred draws per submission fit u32"))
    }

    /// A library build landed: `Some(function)` when it built, `None` when it failed.
    pub fn on_library(&mut self, ticket: JobTicket, outcome: Option<F>) {
        for (state, _) in &mut self.records {
            let DeferredState::Libraries { vs, ps } = state else {
                continue;
            };
            let waits =
                |slot: &LibrarySlot<F>| matches!(slot, LibrarySlot::Pending(t) if *t == ticket);
            if !waits(vs) && !waits(ps) {
                continue;
            }
            let Some(function) = outcome else {
                *state = DeferredState::Failed;
                continue;
            };
            for slot in [&mut *vs, &mut *ps] {
                if waits(slot) {
                    *slot = LibrarySlot::Ready(function);
                }
            }
        }
    }

    /// Move every record whose two libraries are in to the state `resolve` answers for it.
    ///
    /// `resolve` gets the record's template and the vertex and pixel
    /// functions, and answers [`DeferredState::Pipeline`],
    /// [`DeferredState::Ready`] or [`DeferredState::Failed`].
    pub fn advance(&mut self, mut resolve: impl FnMut(&mut R, F, F) -> DeferredState<F, P>) {
        for (state, template) in &mut self.records {
            if let DeferredState::Libraries {
                vs: LibrarySlot::Ready(vs),
                ps: LibrarySlot::Ready(ps),
            } = *state
            {
                *state = resolve(template, vs, ps);
            }
        }
    }

    /// A pipeline build landed: `Some(pipeline)` when it built, `None` when it failed.
    pub fn on_pipeline(&mut self, ticket: JobTicket, outcome: Option<P>) {
        for (state, _) in &mut self.records {
            if *state == DeferredState::Pipeline(ticket) {
                *state = outcome.map_or(DeferredState::Failed, DeferredState::Ready);
            }
        }
    }

    /// Every ticket a record still waits for, each once.
    #[must_use]
    pub fn pending_tickets(&self) -> Vec<JobTicket> {
        let mut tickets = Vec::new();
        let mut note = |ticket: JobTicket| {
            if !tickets.contains(&ticket) {
                tickets.push(ticket);
            }
        };
        for (state, _) in &self.records {
            match state {
                DeferredState::Libraries { vs, ps } => {
                    for slot in [vs, ps] {
                        if let LibrarySlot::Pending(ticket) = slot {
                            note(*ticket);
                        }
                    }
                }
                DeferredState::Pipeline(ticket) => note(*ticket),
                DeferredState::Ready(_) | DeferredState::Failed => {}
            }
        }
        tickets
    }

    /// Act on the records waiting for any of `lost`, builds that can never land.
    ///
    /// Every compile worker is gone, and the jobs they had taken went with
    /// them. A record whose pipeline was lost moves to the state `retry`
    /// answers for its template, which already names both functions; one
    /// whose library was lost fails, since a library cannot be rebuilt from
    /// a record.
    pub fn retry_lost(
        &mut self,
        lost: &[JobTicket],
        mut retry: impl FnMut(&mut R) -> DeferredState<F, P>,
    ) {
        for (state, template) in &mut self.records {
            match state {
                DeferredState::Libraries { vs, ps } => {
                    if [vs, ps]
                        .into_iter()
                        .any(|slot| matches!(slot, LibrarySlot::Pending(t) if lost.contains(t)))
                    {
                        *state = DeferredState::Failed;
                    }
                }
                DeferredState::Pipeline(ticket) if lost.contains(ticket) => {
                    *state = retry(template);
                }
                DeferredState::Pipeline(_) | DeferredState::Ready(_) | DeferredState::Failed => {}
            }
        }
    }

    /// Visit the template and pipeline of every record that built.
    pub fn for_each_ready(&self, mut visit: impl FnMut(&R, P)) {
        for (state, template) in &self.records {
            if let DeferredState::Ready(pipeline) = state {
                visit(template, *pipeline);
            }
        }
    }

    /// The pipeline the placeholder `id` stands for; `None` when it failed or is unknown.
    #[must_use]
    pub fn answer(&self, id: &DeferredPipelineId) -> Option<P> {
        let index = usize::try_from(id.0).ok()?;
        match self.records.get(index)? {
            (DeferredState::Ready(pipeline), _) => Some(*pipeline),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests;
