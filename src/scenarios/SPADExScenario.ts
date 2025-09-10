import * as THREE from 'three';
import { BasicWorld } from '../core/BasicWorld';
import { Spacecraft } from '../core/spacecraft';
import { DockingController } from '../controllers/docking/DockingController';
import { createLogger } from '../utils/logger';

export interface SPADExScenarioConfig {
    failureDistance: number; // Distance at which failure occurs (meters)
    driftVelocity: number; // Velocity of drift after failure (m/s)
    driftDirection?: THREE.Vector3; // Optional custom drift direction
}

export class SPADExScenario {
    private log = createLogger('scenario:SPADEx');
    private world: BasicWorld;
    private config: SPADExScenarioConfig;
    private chaser: Spacecraft | null = null;
    private target: Spacecraft | null = null;
    private originalDockingController: DockingController | null = null;
    private failureTriggered: boolean = false;
    private scenarioActive: boolean = false;
    private failureTimer: number = 0;
    private cinematicCamera: {
        mode: 'chase' | 'overview' | 'close';
        transitionTime: number;
        currentTime: number;
    } = {
        mode: 'chase',
        transitionTime: 10000, // 10 seconds per view
        currentTime: 0
    };

    constructor(world: BasicWorld, config: SPADExScenarioConfig = {
        failureDistance: 2.0, // Trigger failure when 2m apart
        driftVelocity: 0.5, // Drift at 0.5 m/s
    }) {
        this.world = world;
        this.config = config;
    }

    /**
     * Start the SPADEx failure simulation
     * This sets up two spacecraft in a docking scenario that will fail
     */
    public async simulate_failure(): Promise<void> {
        this.log.info('Starting SPADEx failure simulation');
        this.scenarioActive = true;
        this.failureTriggered = false;
        this.failureTimer = 0;

        // Clear existing spacecraft
        const existingSpacecraft = this.world.getSpacecraftList();
        existingSpacecraft.forEach(sc => {
            if (sc !== this.world.getActiveSpacecraft()) {
                this.world.deleteSpacecraft(sc);
            }
        });

        // Create target spacecraft (representing the space station/target satellite)
        this.target = this.world.addSpacecraft(
            new THREE.Vector3(0, 0, 0), // Stationary at origin
            1.5, 1.5, 2.5, // Larger target
            false,
            'SPADEx Target'
        );

        // Create chaser spacecraft (representing the approaching satellite)
        this.chaser = this.world.addSpacecraft(
            new THREE.Vector3(0, 0, -50), // Start 50m away
            1, 1, 2,
            true, // Show RCS cones for dramatic effect
            'SPADEx Chaser'
        );

        // Set chaser as active spacecraft
        this.world.setActiveSpacecraft(this.chaser);

        // Give the target a slight rotation to make it more realistic
        if (this.target.objects.rigid) {
            this.target.objects.rigid.setAngularVelocity({ x: 0, y: 0.02, z: 0 });
        }

        // Start the docking sequence
        await this.startDockingSequence();
    }

    /**
     * Placeholder for AI-controlled success scenario
     * This will be implemented later with AI guidance
     */
    public async simulate_success(): Promise<void> {
        this.log.info('AI-controlled success simulation - placeholder for future implementation');
        // TODO: Implement AI-controlled docking that succeeds
        // This will use the same setup but with AI guidance to prevent failure
        
        // For now, just run the normal docking without failure injection
        await this.simulate_failure();
        // Disable failure trigger for success scenario
        this.failureTriggered = true; // Prevent failure from occurring
    }

    private async startDockingSequence(): Promise<void> {
        if (!this.chaser || !this.target) return;

        // Get the docking controller from the chaser
        this.originalDockingController = this.chaser.dockingController || null;
        
        if (!this.originalDockingController) {
            this.log.error('No docking controller found on chaser spacecraft');
            return;
        }

        // Start automatic docking sequence
        this.originalDockingController.startDocking(this.target, 'front', 'front');
        
        this.log.info('Docking sequence initiated - monitoring for failure trigger');
    }

    /**
     * Update method to be called in the main render loop
     * Monitors docking progress and triggers failure at the right moment
     */
    public update(deltaTime: number): void {
        if (!this.scenarioActive || !this.chaser || !this.target || !this.originalDockingController) {
            return;
        }

        // Update cinematic camera
        this.updateCinematicCamera(deltaTime);

        // Check if we should trigger the failure
        if (!this.failureTriggered && this.shouldTriggerFailure()) {
            this.triggerSPADExFailure();
        }

        // If failure has been triggered, apply continuous drift
        if (this.failureTriggered) {
            this.applyFailureDrift(deltaTime);
        }
    }

    private shouldTriggerFailure(): boolean {
        if (!this.chaser || !this.target || !this.originalDockingController) return false;

        // Check if we're in the final docking phase
        const phase = this.originalDockingController.getDockingPhase();
        if (phase !== 'dock') return false;

        // Check distance between spacecraft
        const range = this.originalDockingController.getRange();
        if (range === null) return false;

        // Trigger failure when very close (simulating the SPADEx scenario)
        return range <= this.config.failureDistance;
    }

    private triggerSPADExFailure(): void {
        if (!this.chaser || !this.target || !this.originalDockingController) return;

        this.log.warn('SPADEx failure triggered! Spacecraft drifting apart...');
        this.failureTriggered = true;

        // Cancel the docking operation
        this.originalDockingController.cancelDocking();

        // Disable autopilot to prevent it from trying to correct
        const autopilot = this.chaser.spacecraftController?.autopilot;
        if (autopilot) {
            autopilot.resetAllModes();
            autopilot.setEnabled(false);
        }

        // Apply initial separation impulse
        this.applySeparationImpulse();

        // Switch to close-up camera for dramatic effect
        this.cinematicCamera.mode = 'close';
        this.cinematicCamera.currentTime = 0;
    }

    private applySeparationImpulse(): void {
        if (!this.chaser || !this.target) return;

        // Calculate separation direction (away from target)
        const chaserPos = this.chaser.getWorldPosition();
        const targetPos = this.target.getWorldPosition();
        const separationDir = new THREE.Vector3().subVectors(chaserPos, targetPos).normalize();

        // Apply custom drift direction if specified
        if (this.config.driftDirection) {
            separationDir.copy(this.config.driftDirection).normalize();
        }

        // Add some random component to make it look more realistic
        const randomOffset = new THREE.Vector3(
            (Math.random() - 0.5) * 0.3,
            (Math.random() - 0.5) * 0.3,
            (Math.random() - 0.5) * 0.3
        );
        separationDir.add(randomOffset).normalize();

        // Apply impulse to both spacecraft (Newton's third law)
        const impulseStrength = this.config.driftVelocity * 0.5; // Split between both craft
        
        if (this.chaser.objects.rigid) {
            const chaserImpulse = separationDir.clone().multiplyScalar(impulseStrength);
            this.chaser.objects.rigid.setLinearVelocity({ x: chaserImpulse.x, y: chaserImpulse.y, z: chaserImpulse.z });
            
            // Add slight rotation for realism
            const angularVel = {
                x: (Math.random() - 0.5) * 0.1,
                y: (Math.random() - 0.5) * 0.1,
                z: (Math.random() - 0.5) * 0.1
            };
            this.chaser.objects.rigid.setAngularVelocity(angularVel);
        }

        if (this.target.objects.rigid) {
            const targetImpulse = separationDir.clone().multiplyScalar(-impulseStrength);
            this.target.objects.rigid.setLinearVelocity({ x: targetImpulse.x, y: targetImpulse.y, z: targetImpulse.z });
        }
    }

    private applyFailureDrift(deltaTime: number): void {
        this.failureTimer += deltaTime;

        // Continue applying drift forces to simulate loss of control
        if (this.failureTimer < 30) { // Apply for 30 seconds
            const driftForce = this.config.driftVelocity * 0.1; // Gentle continuous force
            
            if (this.chaser?.objects.rigid) {
                const currentVel = this.chaser.getWorldVelocity();
                if (currentVel.length() < this.config.driftVelocity * 2) { // Don't let it get too fast
                    const chaserPos = this.chaser.getWorldPosition();
                    const targetPos = this.target?.getWorldPosition() || new THREE.Vector3();
                    const driftDir = new THREE.Vector3().subVectors(chaserPos, targetPos).normalize();
                    
                    const force = driftDir.multiplyScalar(driftForce);
                    // Apply force using physics engine interface
                    const currentLinVel = this.chaser.objects.rigid.getLinearVelocity();
                    this.chaser.objects.rigid.setLinearVelocity({
                        x: currentLinVel.x + force.x * 0.01,
                        y: currentLinVel.y + force.y * 0.01,
                        z: currentLinVel.z + force.z * 0.01
                    });
                }
            }
        }
    }

    private updateCinematicCamera(deltaTime: number): void {
        this.cinematicCamera.currentTime += deltaTime * 1000; // Convert to milliseconds

        // Switch camera modes for cinematic effect
        if (this.cinematicCamera.currentTime >= this.cinematicCamera.transitionTime) {
            this.cinematicCamera.currentTime = 0;
            
            switch (this.cinematicCamera.mode) {
                case 'chase':
                    this.cinematicCamera.mode = 'overview';
                    break;
                case 'overview':
                    this.cinematicCamera.mode = 'close';
                    break;
                case 'close':
                    this.cinematicCamera.mode = 'chase';
                    break;
            }
            
            this.applyCameraMode();
        }
    }

    private applyCameraMode(): void {
        if (!this.chaser || !this.world.camera) return;

        const camera = this.world.camera.camera;
        const chaserPos = this.chaser.getWorldPosition();
        const targetPos = this.target?.getWorldPosition() || new THREE.Vector3();

        switch (this.cinematicCamera.mode) {
            case 'chase':
                // Follow behind the chaser
                const chaseOffset = new THREE.Vector3(0, 2, 5);
                const chasePos = chaserPos.clone().add(chaseOffset);
                camera.position.copy(chasePos);
                camera.lookAt(chaserPos);
                break;

            case 'overview':
                // Wide shot showing both spacecraft
                const midpoint = new THREE.Vector3().addVectors(chaserPos, targetPos).multiplyScalar(0.5);
                const distance = chaserPos.distanceTo(targetPos);
                const overviewPos = midpoint.clone().add(new THREE.Vector3(0, distance * 0.8, distance * 0.8));
                camera.position.copy(overviewPos);
                camera.lookAt(midpoint);
                break;

            case 'close':
                // Close-up of the docking ports
                const closeOffset = new THREE.Vector3(0, 0.5, 1);
                const closePos = chaserPos.clone().add(closeOffset);
                camera.position.copy(closePos);
                camera.lookAt(targetPos);
                break;
        }
    }

    /**
     * Get current scenario status for UI display
     */
    public getStatus(): {
        active: boolean;
        phase: string;
        failureTriggered: boolean;
        distance: number | null;
        timeToFailure: number | null;
    } {
        const range = this.originalDockingController?.getRange() || null;
        const phase = this.originalDockingController?.getDockingPhase() || 'idle';
        
        let timeToFailure: number | null = null;
        if (!this.failureTriggered && range !== null && range > this.config.failureDistance) {
            // Rough estimate based on closing speed
            const closingSpeed = this.originalDockingController?.getClosingSpeed() || 0;
            if (closingSpeed > 0) {
                timeToFailure = (range - this.config.failureDistance) / closingSpeed;
            }
        }

        return {
            active: this.scenarioActive,
            phase: this.failureTriggered ? 'FAILURE - DRIFTING APART' : phase.toUpperCase(),
            failureTriggered: this.failureTriggered,
            distance: range,
            timeToFailure
        };
    }

    /**
     * Stop the scenario and clean up
     */
    public stop(): void {
        this.log.info('Stopping SPADEx scenario');
        this.scenarioActive = false;
        this.failureTriggered = false;
        this.failureTimer = 0;
        
        // Re-enable autopilot if it was disabled
        if (this.chaser?.spacecraftController?.autopilot) {
            this.chaser.spacecraftController.autopilot.setEnabled(true);
        }
    }

    /**
     * Reset scenario to initial state
     */
    public reset(): void {
        this.stop();
        // Could restart the scenario here if needed
    }
}
