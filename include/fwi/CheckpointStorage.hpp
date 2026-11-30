// SPDX-License-Identifier: GPL-3.0-or-later
/**
 * @file CheckpointStorage.hpp
 * @brief Checkpoint storage for the adjoint's forward states
 *
 * Stores simulation state (u, v, a + optional attenuation memory variables)
 * for forward replay during adjoint time stepping.
 *
 * One storage backend: `InMemoryStorage`, holding the slots as MFEM Vectors,
 * either where the run's device policy puts them (`checkpoints.device: auto`)
 * or in host memory, pinned on a GPU run (`checkpoints.device: host`), which
 * takes them out of the device's memory altogether. There is no disk
 * storage; `inversion.checkpoints.storage: disk` is refused.
 */

#ifndef SEM_CHECKPOINT_STORAGE_HPP
#define SEM_CHECKPOINT_STORAGE_HPP

#include <mfem.hpp>
#include <vector>
#include <string>

namespace SEM {

using mfem::real_t;
using mfem::Vector;

/**
 * @brief Single checkpoint: u, v, a + optional attenuation state
 */
struct Checkpoint {
    Vector u;                   // Displacement
    Vector v;                   // Velocity
    Vector a;                   // Acceleration
    Vector attenuation_state;   // Packed attenuation memory (empty if non-visco)
    int step = -1;              // Time step number
    bool valid = false;         // Whether this slot contains data
};

/**
 * @brief Abstract base class for checkpoint storage
 */
class CheckpointStorage {
public:
    virtual ~CheckpointStorage() = default;

    /**
     * @brief Save state to a checkpoint slot
     * @param slot Slot index (0 to num_slots-1)
     * @param u Displacement vector
     * @param v Velocity vector
     * @param a Acceleration vector
     * @param attenuation_state Packed attenuation state (empty if non-visco)
     * @param step Time step number
     */
    virtual void Save(int slot, const Vector& u, const Vector& v,
                      const Vector& a, const Vector& attenuation_state,
                      int step) = 0;

    /**
     * @brief Load state from a checkpoint slot
     * @param slot Slot index
     * @param u Output displacement
     * @param v Output velocity
     * @param a Output acceleration
     * @param attenuation_state Output attenuation state
     * @param step Output time step number
     */
    virtual void Load(int slot, Vector& u, Vector& v, Vector& a,
                      Vector& attenuation_state, int& step) = 0;

    /// Check if a slot contains valid data
    virtual bool IsValid(int slot) const = 0;

    /// Total memory usage in bytes
    virtual size_t MemoryUsage() const = 0;
};

/**
 * @brief In-memory checkpoint storage
 *
 * Holds num_slots slots, each sized on its first Save. By default the slots
 * live where the run's vectors do (MFEM Vector semantics); with on_host, in
 * host memory (pinned on a CUDA/HIP run).
 */
class InMemoryStorage : public CheckpointStorage {
public:
    /**
     * @brief Construct with given number of slots
     * @param num_slots Number of checkpoint slots to allocate
     * @param on_host   Keep the slots in host memory (pinned when a device
     *                  backend is on) instead of where the run's vectors are.
     *                  A save copies the state down and a load copies it back,
     *                  bit for bit; nothing else changes.
     */
    explicit InMemoryStorage(int num_slots, bool on_host = false);

    void Save(int slot, const Vector& u, const Vector& v,
              const Vector& a, const Vector& attenuation_state,
              int step) override;

    void Load(int slot, Vector& u, Vector& v, Vector& a,
              Vector& attenuation_state, int& step) override;

    bool IsValid(int slot) const override;
    size_t MemoryUsage() const override;

private:
    std::vector<Checkpoint> slots_;
    bool on_host_ = false;
};

}  // namespace SEM

#endif  // SEM_CHECKPOINT_STORAGE_HPP
