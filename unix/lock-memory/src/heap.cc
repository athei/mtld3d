// The Lock heap: a second snmalloc instance whose objects live in address
// space a native host hands out through its `reserve` callback.
//
// The namespace is renamed for this translation unit, as snmalloc's own
// `two_alloc_types` test does, so nothing here shares a symbol with the copy
// snmalloc-sys links as the global allocator. Its layout can differ from this
// one: `FlagWord` depends on `NDEBUG`, which the two builds need not agree on.
//
// What touches the host's memory, and under which lock:
//
// - `ReserveRange` calls `reserve(user, size, size)`. Only a refill of the
//   global object range reaches it, on the thread whose allocation found the
//   ranges empty, with the range's `FlagLock` held.
// - The global object range is a `LargeBuddyRange` whose refill and minimum
//   size are both 16 MiB and whose maximum is the whole address space, so
//   every reserve asks for a power of two of at least 16 MiB, aligned to its
//   own size, and nothing is ever handed back to the host.
// - `WindowCommit` is the only code that changes the state of those pages,
//   with `madvise` alone. It runs above the `FlagLock`, as `CommitRange` does
//   in snmalloc's standard configuration.
// - Allocator objects, slab metadata and the pagemap come from `mmap`
//   outside the host's range (`DefaultPal`), so neither a free nor the
//   creation of a thread's allocator, which a free can cause, calls `reserve`.
//   Under the `FlagLock` the instance only edits its buddy tree, calls
//   `reserve` and commits pagemap pages, which is `madvise` too.

#define snmalloc mtld3d_lock_snmalloc

#include <atomic>
#include <errno.h>
#include <snmalloc/backend/backend.h>
#include <snmalloc/backend/base_constants.h>
#include <snmalloc/mem/secondary/default.h>
#include <snmalloc/snmalloc_core.h>
#include <strings.h>
#include <sys/mman.h>

namespace snmalloc
{
  /// The host's callback: `len` read-write bytes aligned to `align`, or null.
  using LockReserve = void* (*)(void* user, size_t len, size_t align);

  /// Where the instance takes address space from, set once per process.
  ///
  /// `state` moves from `Unset` to `Set` when a host names its callback, or
  /// to `Sealed` when the first `Direct3DCreate9` runs without one; neither
  /// moves again. `reserve` and `user` are written before the release store
  /// of `Set` and read after an acquire load that sees it.
  struct LockSource
  {
    static constexpr int Unset = 0;
    static constexpr int Claimed = 1;
    static constexpr int Set = 2;
    static constexpr int Sealed = 3;

    std::atomic<int> state{Unset};
    LockReserve reserve{nullptr};
    void* user{nullptr};
  };

  /// The process's one source: a host has one address window to give.
  constinit LockSource lock_source{};

  /// The base of the object range: address space from the host's `reserve`.
  class ReserveRange
  {
  public:
    static constexpr bool Aligned = true;

    static constexpr bool ConcurrencySafe = true;

    using ChunkBounds = capptr::bounds::Arena;

    constexpr ReserveRange() = default;

    capptr::Arena<void> alloc_range(size_t size)
    {
      if (lock_source.state.load(std::memory_order_acquire) != LockSource::Set)
      {
        return nullptr;
      }
      void* p = lock_source.reserve(lock_source.user, size, size);
      if (p != nullptr && (address_cast(p) & (size - 1)) != 0)
      {
        DefaultPal::error(
          "mtld3d: the Lock memory source returned a range that is not "
          "aligned to its length");
      }
      return capptr::Arena<void>::unsafe_from(p);
    }
  };

  /// A range adapter that guards its parent with a plain spin lock.
  ///
  /// snmalloc's `LockRange` uses a `CombiningLock`, whose holder may run a
  /// waiting thread's refill for it, so `reserve` could run on a thread that
  /// did not allocate. A `FlagLock` keeps every refill on its own thread.
  struct FlagLockRange
  {
    template<typename ParentRange = EmptyRange<>>
    class Type : public ContainsParent<ParentRange>
    {
      using ContainsParent<ParentRange>::parent;

      FlagWord lock{};

    public:
      static constexpr bool Aligned = ParentRange::Aligned;

      using ChunkBounds = typename ParentRange::ChunkBounds;

      static constexpr bool ConcurrencySafe = true;

      constexpr Type() = default;

      CapPtr<void, ChunkBounds> alloc_range(size_t size)
      {
        FlagLock guard(lock);
        return parent.alloc_range(size);
      }

      void dealloc_range(CapPtr<void, ChunkBounds> base, size_t size)
      {
        FlagLock guard(lock);
        parent.dealloc_range(base, size);
      }
    };
  };

  /// Commit and decommit of the host's pages, with `madvise` and nothing else.
  ///
  /// The host keeps the pages read-write; `MADV_FREE_REUSABLE` lets the
  /// kernel take a decommitted page's contents and `MADV_FREE_REUSE` takes
  /// it back, as `PALApple` does without `mmap` or `mprotect`.
  struct WindowCommit
  {
    static constexpr size_t page_size = DefaultPal::page_size;

    template<ZeroMem zero_mem>
    static bool notify_using(void* p, size_t size) noexcept
    {
      while (madvise(p, size, MADV_FREE_REUSE) == -1 && errno == EAGAIN)
        ;
      if constexpr (zero_mem == YesZero)
      {
        ::bzero(p, size);
      }
      return true;
    }

    static void notify_not_using(void* p, size_t size) noexcept
    {
      while (madvise(p, size, MADV_FREE_REUSABLE) == -1 && errno == EAGAIN)
        ;
    }
  };

  /// Refill size of the global object range: 16 MiB, as `MinSizeBits` 24.
  static constexpr size_t ReserveBits = 24;

  /// The ranges of one allocator: objects from the host, metadata from `mmap`.
  template<typename Pagemap>
  struct LockLocalState : BaseLocalStateConstants
  {
  private:
    static constexpr size_t page_size_bits =
      bits::next_pow2_bits_const(DefaultPal::page_size);

    using ObjectBase = Pipe<ReserveRange, PagemapRegisterRange<Pagemap>>;

    using GlobalObjectRange = Pipe<
      ObjectBase,
      LargeBuddyRange<ReserveBits, bits::BITS - 1, Pagemap, ReserveBits>,
      FlagLockRange,
      StaticRange>;

    using ObjectStats =
      Pipe<GlobalObjectRange, CommitRange<WindowCommit>, StatsRange>;

    using ObjectRange = Pipe<
      ObjectStats,
      LargeBuddyRange<
        LocalCacheSizeBits,
        LocalCacheSizeBits,
        Pagemap,
        page_size_bits>>;

    using MetaBase =
      Pipe<PalRange<DefaultPal>, PagemapRegisterRange<Pagemap>>;

    using GlobalMetaR = Pipe<
      MetaBase,
      LargeBuddyRange<
        GlobalCacheSizeBits,
        bits::BITS - 1,
        Pagemap,
        MinBaseSizeBits<DefaultPal>()>,
      GlobalRange>;

    using MetaStats = Pipe<GlobalMetaR, CommitRange<DefaultPal>, StatsRange>;

    using MetaRange = Pipe<
      MetaStats,
      LargeBuddyRange<
        LocalCacheSizeBits,
        LocalCacheSizeBits,
        Pagemap,
        page_size_bits>,
      SmallBuddyRange>;

    ObjectRange object_range;

    MetaRange meta_range;

  public:
    using Stats = StatsCombiner<ObjectStats, MetaStats>;

    /// Allocator objects, before any allocator exists to hold a local range.
    using GlobalMetaRange = Pipe<MetaRange, GlobalRange>;

    ObjectRange* get_object_range()
    {
      return &object_range;
    }

    MetaRange& get_meta_range()
    {
      return meta_range;
    }
  };

  /// The configuration of the Lock heap, after `StandardConfigClientMeta`.
  class LockConfig final : public CommonConfig
  {
    using GlobalPoolState = PoolState<Allocator<LockConfig>>;

  public:
    using Pal = DefaultPal;
    using PagemapEntry = DefaultPagemapEntry<NoClientMetaDataProvider>;
    using ClientMeta = NoClientMetaDataProvider;
    using SecondaryAllocator = DefaultSecondaryAllocator;

  private:
    using ConcretePagemap =
      FlatPagemap<MIN_CHUNK_BITS, PagemapEntry, Pal, false>;

    using Pagemap = BasicPagemap<Pal, ConcretePagemap, PagemapEntry, false>;

  public:
    using LocalState = LockLocalState<Pagemap>;

    using Backend =
      BackendAllocator<Pal, PagemapEntry, Pagemap, DummyAuthmap, LocalState>;

  private:
    SNMALLOC_REQUIRE_CONSTINIT
    inline static GlobalPoolState alloc_pool;

    SNMALLOC_REQUIRE_CONSTINIT
    inline static stl::Atomic<bool> initialised{false};

    SNMALLOC_REQUIRE_CONSTINIT
    inline static FlagWord initialisation_lock{};

    SNMALLOC_SLOW_PATH static void ensure_init_slow()
    {
      if (initialised)
        return;

      with(initialisation_lock, [&]() {
        if (initialised)
          return;

        SecondaryAllocator::initialize();

        LocalEntropy entropy;
        entropy.init<Pal>();
        entropy.make_free_list_key(RemoteAllocator::key_global);
        entropy.make_free_list_key(freelist::Object::key_root);

        Pagemap::concretePagemap.template init<false>();

        initialised.store(true, stl::memory_order_release);
      });
    }

  public:
    static GlobalPoolState& pool()
    {
      return alloc_pool;
    }

    static constexpr Flags Options{};

    SNMALLOC_FAST_PATH static void ensure_init()
    {
      if (SNMALLOC_LIKELY(initialised.load(stl::memory_order_acquire)))
        return;

      ensure_init_slow();
    }

    static bool is_initialised()
    {
      return initialised;
    }
  };

  using Config = LockConfig;
} // namespace snmalloc

#define SNMALLOC_PROVIDE_OWN_CONFIG
#include <snmalloc/snmalloc.h>

using namespace snmalloc;

/// Take `reserve` and `user` as the process's source, unless one was set or the first create ran.
extern "C" bool mtld3d_lock_heap_set_source(LockReserve reserve, void* user)
{
  int expected = LockSource::Unset;
  if (!lock_source.state.compare_exchange_strong(
        expected, LockSource::Claimed, std::memory_order_acq_rel))
  {
    return false;
  }
  lock_source.reserve = reserve;
  lock_source.user = user;
  lock_source.state.store(LockSource::Set, std::memory_order_release);
  return true;
}

/// Close the source to later setters; whether a source is set.
extern "C" bool mtld3d_lock_heap_seal()
{
  int expected = LockSource::Unset;
  lock_source.state.compare_exchange_strong(
    expected, LockSource::Sealed, std::memory_order_acq_rel);
  while (expected == LockSource::Claimed)
  {
    expected = lock_source.state.load(std::memory_order_acquire);
  }
  return expected == LockSource::Set;
}

/// Whether a host named its source.
extern "C" bool mtld3d_lock_heap_has_source()
{
  return lock_source.state.load(std::memory_order_acquire) == LockSource::Set;
}

/// `size` bytes aligned to `align` from the Lock heap, zeroed on request, or null.
extern "C" void* mtld3d_lock_heap_alloc(size_t size, size_t align, bool zeroed)
{
  if (zeroed)
  {
    return alloc<Zero>(aligned_size(align, size));
  }
  return alloc<Uninit>(aligned_size(align, size));
}

/// Free `ptr`, which `mtld3d_lock_heap_alloc(size, align, ..)` returned.
extern "C" void mtld3d_lock_heap_dealloc(void* ptr, size_t size, size_t align)
{
  dealloc(ptr, size, align);
}
