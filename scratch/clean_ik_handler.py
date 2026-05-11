        if res.error_code.val == 1:
            self.get_logger().info('IK cozumu bulundu, dogrulanıyor...')
            # Extract positions
            joint_names = self.get_parameter('arm_joints').value
            positions = []
            for name in joint_names:
                try:
                    idx = res.solution.joint_state.name.index(name)
                    positions.append(res.solution.joint_state.position[idx])
                except ValueError:
                    self.get_logger().error(f'Joint {name} not in IK solution!')
                    self._state = ArmState.ABORTED
                    self._publish_status(ArmState.ABORTED)
                    return
            self._validate_and_execute(positions)
        elif res.error_code.val == -31 and self._ik_retry_count == 0:
            # NO_IK_SOLUTION ve ilk deneme ise, carpisma engelleme kapatip tekrar dene
            self.get_logger().warn('IK çalısmadı (-31). Çarpışma engelleme kapatılarak tekrar deneniyor...')
            req = self._make_ik_request(self._ik_target_pose)
            req.ik_request.avoid_collisions = False
            future = self._ik_client.call_async(req)
            future.add_done_callback(self._on_ik_result)
        else:
            self._ik_retry_count += 1
            if self._ik_retry_count <= self._ik_max_retries:
                self.get_logger().warn(f'IK bulunamadi (kod {res.error_code.val}), farkli seed ile deneniyor ({self._ik_retry_count})...')
                self._try_ik(self._ik_target_pose, seed_state=self._ik_retry_count)
            else:
                self.get_logger().error(f'Tum IK denemeleri basarisiz oldu. Son kod: {res.error_code.val}')
                self._state = ArmState.ABORTED
                self._publish_status(ArmState.ABORTED)
